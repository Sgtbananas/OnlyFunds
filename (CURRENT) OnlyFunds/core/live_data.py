"""Live public market data (Binance spot): research/paper use only, never order placement.

Sources (official public endpoints, no API key):
  REST  https://api.binance.com/api/v3/{klines, ticker/bookTicker, depth, ticker/24hr, time}
  WS    wss://stream.binance.com:9443/stream?streams=<sym>@kline_<interval>/<sym>@bookTicker

Guarantees:
- Only COMPLETED candles are used for signals (REST drops the forming candle; WS uses kline.x == true).
- Quotes carry the exchange event time and the local receive time; anything older than
  ``max_quote_age`` is reported stale and must not be treated as current.
- Candle continuity is checked; gaps are filled only with real candles fetched from the exchange
  (REST backfill), never fabricated. Malformed / inconsistent messages are rejected and counted.
- Rate limits: the REST client tracks Binance's X-MBX-USED-WEIGHT-1M header, honours Retry-After on
  429/418, backs off before the 1-minute weight budget is exhausted, and retries transient errors.
- All times are UTC.
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import numbers
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import requests

from core.coinex_client import INTERVAL_SECONDS
from core.history import COLUMNS, binance_rows_to_frame

logger = logging.getLogger(__name__)

REST_BASE = "https://api.binance.com"
WS_BASE = "wss://stream.binance.com:9443/stream?streams="
# The ONLY endpoints this client may call: public, read-only market data. Anything else is refused.
ALLOWED_PATHS = frozenset({"/api/v3/time", "/api/v3/klines", "/api/v3/ticker/bookTicker", "/api/v3/depth",
                           "/api/v3/ticker/24hr"})
WEIGHT_LIMIT_PER_MIN = 6000  # Binance spot REQUEST_WEIGHT limit (exchangeInfo); we stay well below it
SYNC_FAILURE_RETRY_S = 60     # after a failed clock sync, wait this long before trying again
MAX_BACKFILL_REQUESTS = 50   # per symbol and refresh: many separate holes must not become unlimited requests


class StaleDataError(RuntimeError):
    pass


class FeedError(RuntimeError):
    pass


class ClockError(FeedError):
    """The exchange gave no usable time."""


class ClockUnverifiedError(FeedError):
    """Candles cannot be called complete because the exchange clock is not verified. Quotes are not affected."""


def utc_now_ms() -> int:
    return int(time.time() * 1000)


# --------------------------------------------------------------------------------- REST
_KLINE_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_KLINE_FIELDS = ((1, "Open"), (2, "High"), (3, "Low"), (4, "Close"), (5, "Volume"), (7, "QuoteVolume"), (8, "Trades"))


def _kline_number(value: Any) -> float:
    """A raw exchange value as a finite number (JSON number or plain numeric text); ValueError says why it is not one."""
    if isinstance(value, bool):
        raise ValueError("is a JSON boolean, not a number")
    if value is None:
        raise ValueError("is null, not a number")
    if not isinstance(value, (int, float)) and not (isinstance(value, str) and _KLINE_NUMBER.fullmatch(value)):
        raise ValueError("is not a number")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError("is not finite")
    return number


def _kline_whole(value: Any, limit: int) -> int:
    """A raw exchange value as a whole number in [0, limit), judged on the exact text rather than a rounded float."""
    _kline_number(value)
    try:
        exact = Decimal(value) if isinstance(value, str) else value
        if not 0 <= exact < limit:
            raise ValueError(f"is outside [0, {limit})")
        if exact != int(exact):
            raise ValueError("is not a whole number")
    except ArithmeticError as exc:
        raise ValueError(f"cannot be read exactly ({type(exc).__name__})") from exc
    return int(exact)


def _kline_row(row: Any, step_ms: int, first: Optional[int], last: Optional[int], now_ms: int) -> tuple:
    """(open time or None, numbers by field, problems) for one raw candle row of a normal ``klines`` response."""
    if not isinstance(row, list) or len(row) < 9:
        return None, {}, [f"not a candle row of at least 9 fields: {row!r:.200}"]
    bad: List[str] = []
    values: Dict[str, float] = {}
    opened: Optional[int] = None
    try:
        opened = _kline_whole(row[0], 2 ** 43)
    except ValueError as exc:
        bad.append(f"open time {row[0]!r:.80} {exc}")
    if opened is not None:
        # 3d and 1w candles do not start on multiples of their length since 1970: whole UTC day, then spacing to the first row
        grid = min(step_ms, 86_400_000)
        if opened % grid or (first is not None and (opened - first) % step_ms):
            bad.append(f"open time {opened} is not on the candle grid ({step_ms} ms)")
        if last is not None and opened <= last:
            bad.append(f"open time {opened} {'repeats' if opened == last else 'is before'} an earlier row's {last}")
        if opened > now_ms:
            bad.append(f"open time {opened} is after the exchange clock {now_ms}")
    for n, name in _KLINE_FIELDS:
        try:
            values[name] = _kline_whole(row[n], 2 ** 53) if name == "Trades" else _kline_number(row[n])
        except ValueError as exc:
            bad.append(f"{name} {row[n]!r:.80} {exc}")
            continue
        if name in ("Open", "High", "Low", "Close") and values[name] <= 0:
            bad.append(f"{name} {row[n]!r:.80} is not positive")
        if name in ("Volume", "QuoteVolume") and values[name] < 0:
            bad.append(f"{name} {row[n]!r:.80} is negative")
    if all(k in values for k in ("Open", "High", "Low", "Close")):
        o, h, lo, c = (values[k] for k in ("Open", "High", "Low", "Close"))
        if h < max(o, c, lo) or lo > min(o, c, h):
            bad.append(f"open/high/low/close contradict each other: Open={o!r}, High={h!r}, Low={lo!r}, Close={c!r}")
    return opened, values, bad


def _klines_frame(rows: Any, interval: str, now_ms: Any, where: str) -> pd.DataFrame:
    """A normal ``klines`` response as completed candles. Every raw row is checked before anything is converted or left out;
    one bad row refuses the whole response."""
    if isinstance(now_ms, bool) or not isinstance(now_ms, numbers.Integral) or not 0 < now_ms < 2 ** 43:
        raise FeedError(f"{where}: exchange clock {now_ms!r:.80} is not a whole millisecond time")
    if not isinstance(rows, list):
        raise FeedError(f"{where}: response is {type(rows).__name__}, expected a list of candles: {rows!r:.200}")
    step_ms = INTERVAL_SECONDS[interval] * 1000
    clean, closed, problems = [], [], []
    first = last = None
    for i, row in enumerate(rows):
        opened, values, bad = _kline_row(row, step_ms, first, last, now_ms)
        if bad:
            stamp = row[0] if isinstance(row, list) and row else None
            problems.append(f"row {i} (open time {stamp!r:.80}): {'; '.join(bad)}")
        if opened is not None:
            first = opened if first is None else first
            last = opened if last is None else max(last, opened)
        if not bad:
            clean.append([opened] + row[1:9])
            if opened + step_ms <= now_ms:
                closed.append((opened, values))
    if problems:
        raise FeedError(f"{where}: response refused, {len(problems)} of {len(rows)} rows malformed (exchange clock {now_ms}): "
                        + " | ".join(problems[:5]) + (f" | and {len(problems) - 5} more" if len(problems) > 5 else ""))
    try:
        df = binance_rows_to_frame(clean, interval, now_ms=now_ms)
        same = [int(t) for t in df["created_at"]] == [t for t, _ in closed] and all(
            math.isclose(float(got), want[name], rel_tol=1e-9)
            for _, name in _KLINE_FIELDS for got, (_, want) in zip(df[name], closed))
    except (TypeError, ValueError, OverflowError) as exc:
        raise FeedError(f"{where}: rows could not be read: {type(exc).__name__}: {exc}") from exc
    if not same:
        raise FeedError(f"{where}: the candle table does not match the {len(closed)} completed rows received")
    if not closed:                                       # a valid answer, but nothing to trade on: say so, invent nothing
        problem = f"{where}: no completed candle ({len(rows)} rows received, exchange clock {now_ms})"
        df.attrs["no_completed_data"] = problem
        logger.warning("%s", problem)
    return df


CLOCK_SYNC_MAX_AGE_S = 3600        # the existing re-sync interval of now_ms
CLOCK_DOUBT_MS = 1000              # a larger round-trip bound or local-clock step is not called verified
CLOCK_HTTP_DATE_MS = 5000          # serverTime and the Date header of the same answer (whole seconds) may differ by this much
CLOCK_MAX_OFFSET_MS = 366 * 86_400_000    # a larger difference from the local clock is a wrong unit or a broken clock


def _clock_failure(exc: Exception) -> Dict[str, Any]:
    """A bounded description of a failed clock request. The response body of an HTTP error is left out."""
    text = " ".join(str(exc).split())
    http = re.match(r"HTTP \d+ on \S+", text)
    return {"type": type(exc).__name__, "detail": (http.group(0) if http else text)[:200]}


def _clock_unavailable(reason: str) -> Dict[str, Any]:
    return {"state": "unavailable", "verified": False, "reasons": [reason]}


class BinancePublicClient:
    def __init__(self, session: Optional[requests.Session] = None, timeout: float = 10.0, max_retries: int = 3,
                 min_interval: float = 0.05, weight_budget: float = 0.5, sleep: Callable[[float], None] = time.sleep):
        self.session = session or requests.Session()
        self.timeout, self.max_retries, self.min_interval = timeout, max_retries, min_interval
        self.weight_budget = weight_budget * WEIGHT_LIMIT_PER_MIN
        self.sleep = sleep
        self.used_weight = 0
        self._last = 0.0
        self._lock = threading.Lock()
        self.stats = {"requests": 0, "retries": 0, "rate_limited": 0, "errors": 0, "time_sync_failures": 0}
        self.time_offset_ms = 0          # Binance server time - local time
        self._synced_at = 0.0
        # evidence about the clock, replaced whole (never edited in place) so a reader on another thread sees one record
        self._clock_sync: Optional[Dict[str, Any]] = None       # the last successful synchronization
        self._clock_failed: Optional[Dict[str, Any]] = None     # the last failure since that success
        self._clock_read = threading.local()                    # status of this thread's last now_ms()
        self._clock_logged: set = set()                         # degraded states already logged since the last success
        self._clock_warned = False
        self._sync_lock = threading.RLock()                     # one synchronization at a time; may be held during a request
        self._clock_lock = threading.Lock()                     # guards offset + evidence together; never held during a request
        # Clock provenance: "exchange-synced" after a good sync, "local-fallback" if never synced (offset 0),
        # "stale-offset" if the latest re-sync failed and an older exchange offset is still in use.
        self.clock_source = "local-fallback"
        self.last_time_sync_error: Optional[str] = None
        self._sync_failed_at: Optional[float] = None            # monotonic time of the last failed sync; retries wait

    def now_ms(self) -> int:
        """Exchange-aligned clock. It asks the exchange whenever its status is not verified (never asked, an hour old, the local
        clock moved, ...). When that fails the last known offset (0 if there never was one) is still used for the returned value;
        ``clock_status`` says so, the change is logged once, and ``klines``/``klines_range`` refuse to judge candles with it.
        After a failed sync the next attempt waits ``SYNC_FAILURE_RETRY_S``; candles stay refused meanwhile."""
        with self._sync_lock:
            mono = time.monotonic()
            retry_due = self._sync_failed_at is None or mono - self._sync_failed_at >= SYNC_FAILURE_RETRY_S
            if retry_due and self._needs_sync():
                try:
                    self.sync_time(_caller="now_ms")
                except FeedError:
                    pass        # counted, throttled and logged by sync_time; reported by _note_clock below
        with self._clock_lock:
            local = utc_now_ms()
            now = local + self.time_offset_ms
            status = self._clock_status_at(local, time.monotonic(), now)
        self._note_clock(status)
        self._clock_read.status = status
        return now

    def _needs_sync(self) -> bool:
        with self._clock_lock:
            if self._clock_sync is None:
                return self._synced_at == 0.0 or time.monotonic() - self._synced_at > CLOCK_SYNC_MAX_AGE_S
            local = utc_now_ms()
            return not self._clock_status_at(local, time.monotonic(), local + self.time_offset_ms)["verified"]

    def _verified_now(self, where: str) -> tuple:
        """(clock, its status), or ClockUnverifiedError: an unverified clock can call a forming candle complete."""
        now = self.now_ms()
        status = self._clock_evidence(now)
        if status["verified"] is not True:
            raise ClockUnverifiedError(f"{where}: candles refused, exchange clock not verified: {status['state']} "
                                       f"({', '.join(status['reasons'])})")
        return now, status

    @property
    def _ever_synced(self) -> bool:
        return self.clock_source in ("exchange-synced", "stale-offset")

    def _record_sync_failure(self, exc: Exception, caller: str) -> None:
        """Count a failed synchronization, whether now_ms or a direct caller (run_forward_session) asked for it, and
        start the retry wait. Warns once per failure streak; the count and last error stay in stats and clock_status()."""
        first_failure = self._sync_failed_at is None
        # timed after the failure: a sync that slept (e.g. 429 Retry-After) still waits the full retry period
        self._sync_failed_at = time.monotonic()
        self.stats["time_sync_failures"] += 1
        # bounded text only: an HTTP error body (which can echo request details) never reaches the log
        self.last_time_sync_error = _clock_failure(exc)["detail"]
        self.clock_source = "stale-offset" if self._ever_synced else "local-fallback"
        if first_failure:
            logger.warning("BinancePublicClient.%s: exchange clock sync failed (%s); using %s offset %d ms; "
                           "next attempt in %ds", caller, self.last_time_sync_error, self.clock_source,
                           self.time_offset_ms, SYNC_FAILURE_RETRY_S)

    def sync_time(self, *, _caller: str = "sync_time") -> int:
        """Measure the exchange clock offset. A failure is recorded (count, last error, clock source, retry wait) and
        re-raised, also when called directly."""
        with self._sync_lock:
            m0, t0 = time.monotonic(), utc_now_ms()
            try:
                self._clock_read.http_date = None              # a stale header from an earlier answer must not be compared
                server = self.server_time_ms()
                date_diff = self._http_date_difference(server)
                t1 = utc_now_ms()
                offset = server - (t0 + t1) // 2
                if abs(offset) > CLOCK_MAX_OFFSET_MS:
                    raise ClockError(f"sync_time: serverTime {server} differs from the local clock {t1} by more than a year")
                m1 = time.monotonic()
            except Exception as exc:
                with self._clock_lock:
                    before = self._clock_failed
                    self._clock_failed = dict(_clock_failure(exc), local_ms=t0, count=(before["count"] if before else 0) + 1)
                self._record_sync_failure(exc, _caller)
                raise
            elapsed = (m1 - m0) * 1000
            with self._clock_lock:
                self.time_offset_ms, self._synced_at = offset, m1
                # the server read its clock somewhere inside the request: half of it, plus half of any local clock step
                self._clock_sync = {"offset_ms": offset, "local_ms": t1, "monotonic_s": m1, "http_date_diff_ms": date_diff,
                                    "bound_ms": math.ceil((elapsed + abs((t1 - t0) - elapsed)) / 2)}
                self._clock_failed = None
                self._clock_logged = set()
                self._sync_failed_at = None
                self.last_time_sync_error = None
                self.clock_source = "exchange-synced"
            return offset

    def _http_date_difference(self, server_ms: int) -> Optional[int]:
        """serverTime against the Date header of the same answer; None when there is no readable header to compare with."""
        text = getattr(self._clock_read, "http_date", None)
        try:
            at = parsedate_to_datetime(text) if isinstance(text, str) else None
        except (TypeError, ValueError, IndexError, OverflowError):
            at = None
        if at is None:
            return None
        diff = server_ms - int((at if at.tzinfo else at.replace(tzinfo=timezone.utc)).timestamp() * 1000)
        if abs(diff) > CLOCK_HTTP_DATE_MS:
            raise ClockError(f"sync_time: serverTime {server_ms} differs from the answer's Date header by {diff} ms")
        return diff

    def clock_status(self) -> Dict[str, Any]:
        """What can be substantiated about ``now_ms`` at this moment. Sends no request, waits for none and changes nothing.

        ``state``: ``verified`` (exchange time read within the hour, nothing contradicts it), ``last_verified_offset`` (the
        offset of an earlier success is in use after a failed or overdue refresh), ``never_synchronized`` (no recorded success:
        the local clock plus whatever offset is set), ``unconfirmed_offset`` (a success is recorded, ``reasons`` put it in doubt)."""
        with self._clock_lock:
            local = utc_now_ms()
            return self._clock_status_at(local, time.monotonic(), local + self.time_offset_ms)

    def _clock_status_at(self, local_ms: int, monotonic_s: float, now_ms: int) -> Dict[str, Any]:
        sync, failed, reasons = self._clock_sync, self._clock_failed, []
        out: Dict[str, Any] = {"state": "never_synchronized", "verified": False, "reasons": reasons, "now_ms": now_ms,
                               "local_ms": local_ms, "offset_ms": now_ms - local_ms, "bound_ms": None, "sync_age_s": None,
                               "local_clock_shift_ms": None, "last_sync_local_ms": None, "http_date_diff_ms": None,
                               "failures_since_sync": failed["count"] if failed else 0,
                               "last_failure": dict(failed) if failed else None}
        if failed:
            reasons.append("sync_failed")
        if sync is None:
            if not failed:
                reasons.append("sync_time_set_without_a_sync" if self._synced_at else "sync_not_attempted")
            return out
        age = monotonic_s - sync["monotonic_s"]
        shift = round((local_ms - sync["local_ms"]) - age * 1000)
        out.update(bound_ms=sync["bound_ms"], sync_age_s=round(age, 3), local_clock_shift_ms=shift,
                   last_sync_local_ms=sync["local_ms"], http_date_diff_ms=sync["http_date_diff_ms"])
        if age > CLOCK_SYNC_MAX_AGE_S:
            reasons.append("sync_overdue")
        stale = bool(reasons)
        if out["offset_ms"] != sync["offset_ms"] or self._synced_at != sync["monotonic_s"]:
            reasons.append("offset_not_from_last_sync")
        if abs(shift) > CLOCK_DOUBT_MS:
            reasons.append("local_clock_moved")
        if sync["bound_ms"] > CLOCK_DOUBT_MS:
            reasons.append("sync_too_slow")
        out["state"] = "last_verified_offset" if stale else "unconfirmed_offset" if reasons else "verified"
        out["verified"] = not reasons
        return out

    def _note_clock(self, status: Dict[str, Any]) -> None:
        """Log each degraded state once per successful synchronization, and the recovery once."""
        if status["verified"]:
            if self._clock_warned:
                self._clock_warned = False
                logger.info("BinancePublicClient.now_ms: exchange clock verified again (offset %s ms, bound %s ms)",
                            status["offset_ms"], status["bound_ms"])
            return
        key = (status["state"], tuple(status["reasons"]))
        if key in self._clock_logged:
            return
        self._clock_logged.add(key)
        self._clock_warned = True
        # a sync time set by hand (test clients only; the app never does it) is unverified too, but is not a failure to warn about
        by_hand = status["reasons"] == ["sync_time_set_without_a_sync"]
        logger.log(logging.DEBUG if by_hand else logging.WARNING,
                   "BinancePublicClient.now_ms: exchange clock not verified: %s (%s); using local clock %s + offset %s ms; "
                       "failures since last sync %s; last failure %s; not repeated until the next successful sync",
                       status["state"], ", ".join(status["reasons"]), status["local_ms"], status["offset_ms"],
                       status["failures_since_sync"], status["last_failure"])

    def _clock_evidence(self, now_ms: Any) -> Dict[str, Any]:
        """The status that belongs to the clock value this thread just read."""
        status = getattr(self._clock_read, "status", None)
        if status is None or status["now_ms"] != now_ms:
            return _clock_unavailable("clock_value_not_from_this_client")
        return copy.deepcopy(status)

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        if path not in ALLOWED_PATHS:
            raise PermissionError(f"refusing non-allowlisted endpoint {path} (market data only)")
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            with self._lock:
                wait = self.min_interval - (time.monotonic() - self._last)
                if wait > 0:
                    self.sleep(wait)
                if self.used_weight > self.weight_budget:  # slow down before Binance has to tell us
                    self.sleep(60 - datetime.now(timezone.utc).second + 1)
                    self.used_weight = 0
                self._last = time.monotonic()
            self.stats["requests"] += 1
            try:
                r = self.session.get(REST_BASE + path, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                last_exc = FeedError(f"network error on {path}: {type(exc).__name__}")
                self.stats["retries"] += 1
                self.sleep(min(2 ** attempt, 10))
                continue
            w = r.headers.get("X-MBX-USED-WEIGHT-1M") if hasattr(r, "headers") else None
            self._clock_read.http_date = r.headers.get("Date") if hasattr(r, "headers") else None
            if w and str(w).isdigit():
                self.used_weight = int(w)
            if r.status_code in (418, 429):
                self.stats["rate_limited"] += 1
                retry_after = float(r.headers.get("Retry-After", 60)) if hasattr(r, "headers") else 60.0
                last_exc = FeedError(f"rate limited ({r.status_code}); retry after {retry_after}s")
                self.sleep(retry_after)
                continue
            if r.status_code >= 500:
                last_exc = FeedError(f"HTTP {r.status_code} on {path}")
                self.stats["retries"] += 1
                self.sleep(min(2 ** attempt, 10))
                continue
            if r.status_code != 200:
                self.stats["errors"] += 1
                raise FeedError(f"HTTP {r.status_code} on {path}: {r.text[:200]}")
            try:
                return r.json()
            except ValueError:
                self.stats["errors"] += 1
                raise FeedError(f"malformed JSON from {path}")
        self.stats["errors"] += 1
        raise last_exc or FeedError(f"request to {path} failed")

    def server_time_ms(self) -> int:
        """The exchange clock. A malformed answer is a ClockError, so the callers that handle feed errors handle it."""
        payload = self._get("/api/v3/time")
        try:
            raw = payload["serverTime"]
        except (KeyError, TypeError) as exc:
            raise ClockError(f"server_time_ms: /api/v3/time answer ({type(payload).__name__}) has no serverTime") from exc
        try:
            if isinstance(raw, str) and len(raw) > 64:
                raise ValueError("is far too long")
            server = int(raw)                                   # raises as before for text, null, containers, NaN, Infinity
            if _kline_whole(raw, 2 ** 43) == 0:
                raise ValueError("is zero")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ClockError(f"server_time_ms: serverTime is not a millisecond time ({type(raw).__name__} {raw!r:.40})") from exc
        return server

    def klines(self, symbol: str, interval: str, limit: int = 500, now_ms: Optional[int] = None) -> pd.DataFrame:
        """The newest completed candles. A malformed response is refused whole with FeedError; a valid response without a
        completed candle gives an empty table, a warning and ``attrs["no_completed_data"]``."""
        if not isinstance(interval, str) or interval not in INTERVAL_SECONDS:
            raise ValueError(f"klines {symbol}: unsupported interval {interval!r}")
        rows = self._get("/api/v3/klines", {"symbol": symbol, "interval": interval, "limit": int(min(limit, 1000))})
        # one clock, read after the response, judges every row
        where = f"klines {symbol} {interval}"
        clock_ms, clock = self._verified_now(where) if now_ms is None else (now_ms, _clock_unavailable("caller_supplied_clock"))
        df = _klines_frame(rows, interval, clock_ms, where)
        df.attrs["clock"] = clock
        df.attrs.update({"source": "binance-rest", "symbol": symbol, "interval": interval,
                         "collected_utc": datetime.now(timezone.utc).isoformat()})
        return df

    def klines_range(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        """Completed candles with open time in [start_ms, end_ms) (used for backfill after a gap)."""
        rows = self._get("/api/v3/klines", {"symbol": symbol, "interval": interval, "startTime": start_ms,
                                            "endTime": end_ms - 1, "limit": 1000})
        where = f"klines_range {symbol} {interval} [{start_ms}, {end_ms})"
        if not isinstance(rows, list):
            raise FeedError(f"{where}: response is {type(rows).__name__}, expected a list of candles")
        numeric = ((1, "Open"), (2, "High"), (3, "Low"), (4, "Close"), (5, "Volume"), (7, "QuoteVolume"), (8, "Trades"))
        good, bad = [], []
        for i, row in enumerate(rows):
            if not (isinstance(row, list) and len(row) >= 9 and type(row[0]) is int and 0 <= row[0] < 2 ** 43):
                bad.append((i, f"not a candle row with a millisecond open time: {row!r:.200}"))
                continue
            # checked here because the table conversion below turns true/false into 1/0
            flags = [f"{name} {row[n]!r} is a JSON boolean, not a number" for n, name in numeric if isinstance(row[n], bool)]
            if flags:
                bad.append((i, "; ".join(flags)))
            else:
                good.append(row)
        clock_ms, clock = self._verified_now(where)
        try:
            df = binance_rows_to_frame(good, interval, now_ms=clock_ms)
        except (TypeError, ValueError, OverflowError) as exc:
            raise FeedError(f"{where}: rows could not be read: {type(exc).__name__}: {exc}") from exc
        df.attrs["malformed_rows"] = bad     # (row number, condition); the backfill reports them
        df.attrs["clock"] = clock
        return df

    def book_ticker(self, symbol: str) -> Dict[str, Any]:
        d = self._get("/api/v3/ticker/bookTicker", {"symbol": symbol})
        return {"bid": float(d["bidPrice"]), "ask": float(d["askPrice"]), "bid_qty": float(d["bidQty"]),
                "ask_qty": float(d["askQty"])}

    def depth(self, symbol: str, limit: int = 100) -> Dict[str, Any]:
        d = self._get("/api/v3/depth", {"symbol": symbol, "limit": limit})
        return {"bids": [(float(p), float(q)) for p, q in d["bids"]],
                "asks": [(float(p), float(q)) for p, q in d["asks"]], "last_update_id": d.get("lastUpdateId")}

    def ticker_24h(self, symbol: str) -> Dict[str, Any]:
        d = self._get("/api/v3/ticker/24hr", {"symbol": symbol})
        return {"last": float(d["lastPrice"]), "volume": float(d["volume"]), "quote_volume": float(d["quoteVolume"]),
                "price_change_pct": float(d["priceChangePercent"]), "trades": int(d["count"])}


# --------------------------------------------------------------------------------- snapshot
@dataclass
class MarketSnapshot:
    source: str
    symbol: str
    received_ms: int
    bid: float
    ask: float
    bid_qty: float
    ask_qty: float
    exchange_ms: Optional[int] = None
    depth_bid_usd: Dict[str, float] = field(default_factory=dict)   # within N bps of mid
    depth_ask_usd: Dict[str, float] = field(default_factory=dict)
    # True when the fetched order book did not reach the band edge, i.e. the figure is only a lower bound
    depth_lower_bound: Dict[str, bool] = field(default_factory=dict)
    quote_volume_24h: Optional[float] = None
    received_mono: Optional[float] = field(default=None, repr=False, compare=False)   # elapsed clock at receipt; not recorded

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    @property
    def spread_bps(self) -> float:
        return (self.ask - self.bid) / self.mid * 1e4

    def age_s(self, now_ms: Optional[int] = None) -> float:
        """Seconds since receipt. Measured on the elapsed clock when known: a step of the computer's clock cannot make a quote
        look fresh, old or future."""
        if now_ms is None and self.received_mono is not None:
            return time.monotonic() - self.received_mono
        return ((now_ms if now_ms is not None else utc_now_ms()) - self.received_ms) / 1000

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("received_mono")               # meaningless outside this process
        d.update({"mid": self.mid, "spread_bps": self.spread_bps,
                  "received_utc": datetime.fromtimestamp(self.received_ms / 1000, timezone.utc).isoformat()})
        return d


def validate_quote(bid: float, ask: float) -> None:
    if not (bid > 0 and ask > 0):
        raise FeedError(f"non-positive quote bid={bid} ask={ask}")
    if bid >= ask:
        raise FeedError(f"crossed/locked book bid={bid} ask={ask}")


def depth_within(levels: List, mid: float, bps: float, side: str) -> float:
    lim = mid * (1 - bps / 1e4) if side == "bid" else mid * (1 + bps / 1e4)
    ok = (lambda p: p >= lim) if side == "bid" else (lambda p: p <= lim)
    return float(sum(p * q for p, q in levels if ok(p)))


def take_snapshot(client: BinancePublicClient, symbol: str, with_depth: bool = True,
                  depth_levels: int = 1000) -> MarketSnapshot:
    bt = client.book_ticker(symbol)
    validate_quote(bt["bid"], bt["ask"])
    snap = MarketSnapshot("binance-rest", symbol, utc_now_ms(), bt["bid"], bt["ask"], bt["bid_qty"], bt["ask_qty"],
                          received_mono=time.monotonic())
    if with_depth:
        d = client.depth(symbol, depth_levels)
        for bps in (10, 50):
            snap.depth_bid_usd[f"{bps}bps"] = depth_within(d["bids"], snap.mid, bps, "bid")
            snap.depth_ask_usd[f"{bps}bps"] = depth_within(d["asks"], snap.mid, bps, "ask")
            far_bid = d["bids"][-1][0] if d["bids"] else snap.mid
            far_ask = d["asks"][-1][0] if d["asks"] else snap.mid
            snap.depth_lower_bound[f"{bps}bps"] = bool(far_bid > snap.mid * (1 - bps / 1e4)
                                                       or far_ask < snap.mid * (1 + bps / 1e4))
    return snap


# --------------------------------------------------------------------------------- candles
class CandleBuffer:
    """Completed candles for one (symbol, interval). Rejects malformed/out-of-order data; detects gaps."""

    def __init__(self, symbol: str, interval: str, maxlen: int = 2000):
        self.symbol, self.interval, self.maxlen = symbol, interval, maxlen
        self.step_ms = INTERVAL_SECONDS[interval] * 1000
        self.rows: List[Dict[str, Any]] = []
        # cumulative since start: "gaps"/"missing_candles" are everything ever detected (gap_status: what is missing now)
        self.stats = {"accepted": 0, "duplicates": 0, "rejected": 0, "gaps": 0, "missing_candles": 0}
        self.pending_gaps: List[tuple] = []   # (start_ms, end_ms) to backfill from the exchange
        self.retention_gaps: List[tuple] = []  # still missing, but older than this full buffer can ever hold
        self.lock = threading.RLock()         # the WebSocket thread and the REST refresh share this buffer
        self._times: set = set()              # open times held in ``rows``

    @staticmethod
    def valid(c: Dict[str, Any]) -> bool:
        try:
            o, h, l, cl, v = (float(c[k]) for k in ("Open", "High", "Low", "Close", "Volume"))
        except (KeyError, TypeError, ValueError):
            return False
        if not all(math.isfinite(x) for x in (o, h, l, cl, v)):
            return False
        return min(o, h, l, cl) > 0 and v >= 0 and h >= max(o, cl, l) and l <= min(o, cl, h)

    def _refusal(self, c: Dict[str, Any]) -> str:
        """The exact condition behind a rejection (wording only; ``valid`` and ``_add`` decide)."""
        bad = []
        for key in ("Open", "High", "Low", "Close", "Volume"):
            try:
                if not math.isfinite(float(c[key])):
                    bad.append(f"{key} {c[key]!r} is not finite")
            except KeyError:
                bad.append(f"{key} is missing")
            except (TypeError, ValueError):
                bad.append(f"{key} {c[key]!r} is not a number")
        if bad:
            return "; ".join(bad)
        if not self.valid(c):
            return ("prices are not positive, volume is negative, or open/high/low/close contradict each other: "
                    + ", ".join(f"{k}={c[k]!r}" for k in ("Open", "High", "Low", "Close", "Volume")))
        return f"open time is not on the {self.interval} grid"

    def add(self, c: Dict[str, Any]) -> str:
        with self.lock:
            return self._add(c)

    def _trim(self) -> None:
        if len(self.rows) > self.maxlen:
            self._times.difference_update(r["created_at"] for r in self.rows[:-self.maxlen])
            self.rows = self.rows[-self.maxlen:]

    def _add(self, c: Dict[str, Any]) -> str:
        if not self.valid(c) or int(c["created_at"]) % self.step_ms != 0:
            self.stats["rejected"] += 1
            logger.warning("CandleBuffer %s %s: candle at %r rejected: %s", self.symbol, self.interval, c.get("created_at"),
                           self._refusal(c))
            return "rejected"
        t = int(c["created_at"])
        if t in self._times:
            self.stats["duplicates"] += 1
            return "duplicate"
        if self.rows:
            last = self.rows[-1]["created_at"]
            if t < last:
                self.rows.append(self._norm(c))   # a backfilled candle filling a known gap
                self._times.add(t)
                self.rows.sort(key=lambda r: r["created_at"])
                self.stats["accepted"] += 1
                self._trim()
                return "backfilled"
            if t - last > self.step_ms:
                missing = (t - last) // self.step_ms - 1
                self.stats["gaps"] += 1
                self.stats["missing_candles"] += int(missing)
                self.pending_gaps.append((last + self.step_ms, t))
        self.rows.append(self._norm(c))
        self._times.add(t)
        self.stats["accepted"] += 1
        self._trim()
        return "accepted"

    @staticmethod
    def _norm(c: Dict[str, Any]) -> Dict[str, Any]:
        out = {k: float(c[k]) for k in ("Open", "High", "Low", "Close", "Volume")}
        out["created_at"] = int(c["created_at"])
        out["QuoteVolume"] = float(c.get("QuoteVolume", 0.0) or 0.0)
        out["Trades"] = int(c.get("Trades", 0) or 0)
        return out

    def extend_frame(self, df: pd.DataFrame) -> None:
        for rec in df.to_dict("records"):
            self.add(rec)

    def _missing(self, start: int, end: int) -> List[tuple]:
        """The exact portions of [start, end) whose candles are not held."""
        out, cursor = [], start
        for r in self.rows:
            t = r["created_at"]
            if t >= end:
                break
            if t >= cursor:
                if t > cursor:
                    out.append((cursor, t))
                cursor = t + self.step_ms
        if cursor < end:
            out.append((cursor, end))
        return out

    def reconcile_gaps(self) -> List[tuple]:
        """Reduce every gap to the candles actually missing now; only a held candle closes a portion. Portions older than
        the oldest row of a full buffer can never be held again: they move to ``retention_gaps`` and are not requested."""
        with self.lock:
            oldest = self.rows[0]["created_at"] if self.rows and len(self.rows) >= self.maxlen else None
            pending, aged, done = [], list(self.retention_gaps), None
            for start, end in sorted(self.pending_gaps):
                for run in self._missing(start if done is None else max(start, done), end):
                    (aged if oldest is not None and run[0] < oldest else pending).append(run)
                done = end if done is None else max(done, end)
            merged: List[tuple] = []
            for start, end in sorted(aged):
                if merged and start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
                else:
                    merged.append((start, end))
            self.pending_gaps, self.retention_gaps = pending, merged
            return list(pending)

    def gap_status(self) -> Dict[str, Any]:
        """What is missing NOW (``stats`` are cumulative)."""
        with self.lock:
            self.reconcile_gaps()
            out: Dict[str, Any] = {}
            for name, gaps in (("open", self.pending_gaps), ("retention", self.retention_gaps)):
                out[name + "_gaps"] = [list(g) for g in gaps]
                out[name + "_missing_candles"] = sum((b - a) // self.step_ms for a, b in gaps)
            return out

    def missing_in_last(self, n: int) -> int:
        with self.lock:
            t = [r["created_at"] for r in self.rows[-n:]]
        return int(sum(max(0, (b - a) // self.step_ms - 1) for a, b in zip(t, t[1:])))

    def to_frame(self) -> pd.DataFrame:
        with self.lock:
            rows = list(self.rows)
        if not rows:
            return pd.DataFrame(columns=COLUMNS)
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["created_at"], unit="ms", utc=True)
        return df[COLUMNS].reset_index(drop=True)


def parse_ws_kline(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Completed candle from a Binance kline stream message, or None (still forming / not a kline)."""
    k = msg.get("k") if isinstance(msg, dict) else None
    if not k or not k.get("x"):
        return None
    return {"created_at": int(k["t"]), "Open": k["o"], "High": k["h"], "Low": k["l"], "Close": k["c"],
            "Volume": k["v"], "QuoteVolume": k.get("q", 0), "Trades": k.get("n", 0), "symbol": k.get("s"),
            "interval": k.get("i"), "event_ms": msg.get("E")}


def parse_ws_book_ticker(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(msg, dict) or "b" not in msg or "a" not in msg or "s" not in msg:
        return None
    return {"symbol": msg["s"], "bid": float(msg["b"]), "ask": float(msg["a"]), "bid_qty": float(msg["B"]),
            "ask_qty": float(msg["A"])}


def _backfill_column_problem(df: pd.DataFrame) -> Optional[str]:
    """Why a response's columns cannot be read one value per field, or None. (Converting rows would keep only the last one.)"""
    names = list(df.columns)
    if df.columns.nlevels != 1 or not all(isinstance(n, str) for n in names):
        return f"columns {names!r} are nested or not plain names"
    seen: Dict[str, List[str]] = {}
    for n in names:
        seen.setdefault(n.strip().casefold(), []).append(n)
    twice = [same for same in seen.values() if len(same) > 1]
    return f"columns {twice!r} are duplicated or ambiguous (all columns: {names!r})" if twice else None


def _backfill_row_problem(row: Dict[str, Any], symbol: str, interval: str, start: int, end: int) -> Optional[str]:
    """Why a backfilled row may not be used for the request [start, end), or None."""
    t = row.get("created_at")
    if isinstance(t, bool) or not isinstance(t, numbers.Real) or not math.isfinite(t) or int(t) != t:
        return f"created_at {t!r} is missing or not a whole millisecond time"
    if not start <= t < end:
        return f"open time {int(t)} is outside the requested range"
    if int(t) % (INTERVAL_SECONDS[interval] * 1000):
        return f"open time {int(t)} is not on the {interval} grid"
    for key, mine in (("symbol", symbol), ("interval", interval)):
        if key in row and row[key] != mine:
            return f"{key} is {row[key]!r}, expected {mine!r}"
    for key in ("Open", "High", "Low", "Close", "Volume", "QuoteVolume", "Trades"):
        if key not in row and key in ("QuoteVolume", "Trades"):
            continue                                     # optional: the buffer already allows a row without them
        try:
            ok = isinstance(row[key], numbers.Real) and not isinstance(row[key], bool) and math.isfinite(row[key])
        except (KeyError, OverflowError):
            ok = False
        if not ok:
            return f"{key} {row.get(key)!r} is missing or not a finite number"
        if key in ("QuoteVolume", "Trades") and row[key] < 0:
            return f"{key} {row[key]!r} is negative"
        if key == "Trades" and int(row[key]) != row[key]:
            return f"Trades {row[key]!r} is not a whole count"
    if not CandleBuffer.valid(row):
        return "prices are not positive, volume is negative, or open/high/low/close contradict each other"
    return None


# --------------------------------------------------------------------------------- live market
class LiveMarket:
    """REST-first live market data with optional WebSocket streaming and health tracking."""

    def __init__(self, symbols: List[str], interval: str, client: Optional[BinancePublicClient] = None,
                 history: int = 600, max_quote_age_s: float = 15.0, use_websocket: bool = False):
        self.symbols, self.interval = list(symbols), interval
        self.client = client or BinancePublicClient()
        self.history, self.max_quote_age_s = history, max_quote_age_s
        self.buffers = {s: CandleBuffer(s, interval, maxlen=max(history, 2000)) for s in symbols}
        self.quotes: Dict[str, MarketSnapshot] = {}
        self.health: Dict[str, Any] = {"ws_messages": 0, "ws_reconnects": 0, "ws_malformed": 0, "ws_last_ms": None,
                                       "rest_backfills": 0, "stale_quotes": 0,
                                       # backfill counters are cumulative; feed_health adds what is missing now
                                       "recovered_candles": 0, "backfill_failures": 0, "backfill_incomplete": 0,
                                       "backfill_rejected_rows": 0, "backfill_duplicate_rows": 0}
        self._gap_problem: Dict[str, str] = {}    # symbol -> latest reason its gaps are not filled
        self._gap_resume: Dict[str, int] = {}     # symbol -> where the request limit stopped the last refresh
        self._candle_clock: Dict[str, Dict[str, Any]] = {}    # symbol -> clock status of its newest klines response
        self._clock_unproven: set = set()    # symbols holding REST candles that came without a verified clock
        self._ws: Optional["BinanceStream"] = None
        if use_websocket:
            self._ws = BinanceStream(symbols, interval, self._on_ws)
            self._ws.start()

    # REST refresh of completed candles (also fills gaps from the exchange)
    def refresh_candles(self, symbol: str) -> pd.DataFrame:
        buf = self.buffers[symbol]
        df = self.client.klines(symbol, self.interval, limit=min(self.history, 1000))
        clock = getattr(df, "attrs", {}).get("clock") or _clock_unavailable("client_gives_no_clock_status")
        self._candle_clock[symbol] = copy.deepcopy(clock)
        if clock["verified"] is not True:
            self._clock_unproven.add(symbol)
        buf.extend_frame(df)
        self._backfill(symbol, buf)
        return buf.to_frame()

    def _clock_for(self, symbol: str) -> Dict[str, Any]:
        """The clock status that covers every REST candle held for this symbol (streamed ones are closed by the exchange's own
        flag): the newest response's, and never verified once any response or backfill came without a verified clock."""
        clock = copy.deepcopy(self._candle_clock.get(symbol) or _clock_unavailable("no_candles_yet"))
        if clock["verified"] and symbol in self._clock_unproven:
            clock.update(state="unconfirmed_offset", verified=False, reasons=["older_candles_unverified"])
        return clock

    def _problem(self, symbol: str, message: str) -> None:
        self._gap_problem[symbol] = message
        logger.warning("LiveMarket backfill %s %s: %s", symbol, self.interval, message)

    def _backfill(self, symbol: str, buf: CandleBuffer) -> None:
        """Ask the exchange once for each missing portion. Whatever is not held afterwards stays pending for the next refresh."""
        aged = list(buf.retention_gaps)
        gaps = buf.reconcile_gaps()
        resume = self._gap_resume.pop(symbol, None)
        if resume is not None:                           # continue after the portions tried last time
            gaps = [g for g in gaps if g[0] >= resume] + [g for g in gaps if g[0] < resume]
        added: set = set()
        requests_left, where = MAX_BACKFILL_REQUESTS, ""
        try:
            for start, end in gaps:
                cursor: Optional[int] = start
                while cursor is not None and cursor < end:     # long outages: page through the whole gap
                    if requests_left == 0:
                        self._gap_resume[symbol] = cursor
                        self._problem(symbol, f"request limit {MAX_BACKFILL_REQUESTS} reached at {cursor}; the rest waits "
                                              f"for the next refresh")
                        return
                    requests_left -= 1
                    where = f"request [{cursor}, {end})"
                    cursor = self._backfill_page(symbol, buf, cursor, end, added)
        except (FeedError, TimeoutError, ConnectionError, requests.RequestException) as exc:
            self.health["backfill_failures"] += 1        # keep the gaps: the next refresh tries them again
            self._problem(symbol, f"{where} failed ({type(exc).__name__}: {exc}); will retry on the next refresh")
        finally:
            with buf.lock:
                left = buf.reconcile_gaps()
                dropped = sorted(t for t in added if t not in buf._times)
                new_aged = buf.retention_gaps != aged
            self.health["recovered_candles"] += len(added) - len(dropped)
            if dropped:
                self._problem(symbol, f"{len(dropped)} fetched candles from {dropped[0]} to {dropped[-1]} did not fit in the "
                                      f"{buf.maxlen}-candle buffer and are not counted as recovered")
            if new_aged:
                self._problem(symbol, f"beyond the {buf.maxlen}-candle buffer, cannot be recovered here: {buf.retention_gaps}")
            if left:
                self.health["backfill_incomplete"] += 1
                logger.warning("LiveMarket backfill %s %s: still missing %s", symbol, self.interval, left)
            elif not buf.retention_gaps:
                self._gap_problem.pop(symbol, None)

    def _backfill_page(self, symbol: str, buf: CandleBuffer, start: int, end: int, added: set) -> Optional[int]:
        """One range request. Returns the next time to ask from, or None when this answer made no progress."""
        got = self.client.klines_range(symbol, self.interval, start, end)
        self.health["rest_backfills"] += 1
        where = f"request [{start}, {end})"
        if not isinstance(got, pd.DataFrame):
            raise FeedError(f"response is {type(got).__name__}, expected a candle table")
        for i, problem in got.attrs.get("malformed_rows", ()):
            self.health["backfill_rejected_rows"] += 1
            self._problem(symbol, f"{where} raw row {i} rejected: {problem}")
        layout = _backfill_column_problem(got)
        if layout:                                       # refuse the whole page before any value can be lost
            raise FeedError(f"page of {len(got)} rows refused: {layout}")
        newest = None
        for i, row in enumerate(got.to_dict("records")):
            problem = _backfill_row_problem(row, symbol, self.interval, start, end)
            result = None if problem else buf.add(row)
            if problem or result == "rejected":
                self.health["backfill_rejected_rows"] += 1
                self._problem(symbol, f"{where} row {i} rejected: {problem or 'candle buffer refused it'}")
                continue
            t = int(row["created_at"])
            if result == "duplicate":
                self.health["backfill_duplicate_rows"] += 1
                self._problem(symbol, f"{where} row {i} not used: a candle for {t} is already held or was already returned")
            else:
                added.add(t)
                if not (got.attrs.get("clock") or {}).get("verified"):
                    self._clock_unproven.add(symbol)
            newest = t if newest is None else max(newest, t)
        if newest is None:                               # nothing usable there: stays missing (never fabricated)
            self._problem(symbol, f"{where} returned {len(got)} rows and no usable candle; still missing")
            return None
        return newest + buf.step_ms

    def completed_klines(self, symbol: str, interval: Optional[str] = None, limit: Optional[int] = None) -> pd.DataFrame:
        if interval and interval != self.interval:
            raise ValueError(f"LiveMarket configured for {self.interval}, asked for {interval}")
        df = self.refresh_candles(symbol)
        out = df.tail(limit or self.history).reset_index(drop=True)
        out.attrs.update({"source": "binance-live", "symbol": symbol, "interval": self.interval,
                          "clock": self._clock_for(symbol)})
        return out

    def snapshot(self, symbol: str, with_depth: bool = True) -> MarketSnapshot:
        ws_q = self.quotes.get(symbol)
        if ws_q is not None and not with_depth and 0 <= ws_q.age_s() <= self.max_quote_age_s:
            return ws_q
        snap = take_snapshot(self.client, symbol, with_depth)
        self.quotes[symbol] = snap
        return snap

    def quote(self, symbol: str) -> MarketSnapshot:
        """Current best bid/ask; raises StaleDataError rather than returning an old price."""
        snap = self.snapshot(symbol, with_depth=False)
        age = snap.age_s()
        if not 0 <= age <= self.max_quote_age_s:
            self.health["stale_quotes"] += 1
            if age < 0:
                raise StaleDataError(f"{symbol} quote is {-age:.1f}s in the future")
            raise StaleDataError(f"{symbol} quote is {age:.1f}s old")
        return snap

    def _on_ws(self, kind: str, payload: Dict[str, Any]) -> None:
        self.health["ws_messages"] += 1
        self.health["ws_last_ms"] = utc_now_ms()
        if kind == "kline" and payload["symbol"] in self.buffers:
            self.buffers[payload["symbol"]].add(payload)
        elif kind == "quote":
            try:
                validate_quote(payload["bid"], payload["ask"])
            except FeedError:
                self.health["ws_malformed"] += 1
                return
            self.quotes[payload["symbol"]] = MarketSnapshot("binance-ws", payload["symbol"], utc_now_ms(),
                                                           payload["bid"], payload["ask"], payload["bid_qty"],
                                                           payload["ask_qty"], received_mono=time.monotonic())
        elif kind == "malformed":
            self.health["ws_malformed"] += 1
        elif kind == "reconnect":
            self.health["ws_reconnects"] += 1

    def feed_health(self) -> Dict[str, Any]:
        h = dict(self.health)
        h["buffers"] = {s: dict(b.stats, rows=len(b.rows)) for s, b in self.buffers.items()}
        # outstanding now, per symbol: "open" portions are asked for again on refresh, "retention" ones no longer fit the buffer
        status = {s: dict(b.gap_status(), buffer_capacity=b.maxlen, problem=self._gap_problem.get(s))
                  for s, b in self.buffers.items()}
        h["incomplete_gaps"] = {s: g for s, g in status.items() if g["open_gaps"] or g["retention_gaps"]}
        h["open_missing_candles"] = sum(g["open_missing_candles"] for g in status.values())
        h["retention_missing_candles"] = sum(g["retention_missing_candles"] for g in status.values())
        h["gap_status"] = ("incomplete" if h["open_missing_candles"] else
                           "retention_limited" if h["retention_missing_candles"] else "complete")
        h["rest"] = dict(self.client.stats)
        status = getattr(self.client, "clock_status", None)
        h["clock"] = status() if callable(status) else _clock_unavailable("client_gives_no_clock_status")
        h["candle_clock"] = {s: {"state": c["state"], "verified": c["verified"], "reasons": list(c["reasons"])}
                             for s, c in ((s, self._clock_for(s)) for s in list(self._candle_clock))}
        if self._ws:
            h["ws_alive"] = self._ws.alive()
        return h

    def close(self) -> None:
        if self._ws:
            self._ws.stop()


class BinanceStream:
    """Background WebSocket reader with stale detection and reconnect (exponential back-off)."""

    def __init__(self, symbols: List[str], interval: str, callback: Callable[[str, Dict[str, Any]], None],
                 stale_after_s: float = 30.0, max_backoff_s: float = 60.0):
        streams = "/".join(f"{s.lower()}@kline_{interval}/{s.lower()}@bookTicker" for s in symbols)
        self.url = WS_BASE + streams
        self.callback, self.stale_after_s, self.max_backoff_s = callback, stale_after_s, max_backoff_s
        self._running = False
        self._last_msg = 0.0
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def alive(self) -> bool:
        return self._running and (time.monotonic() - self._last_msg) < self.stale_after_s

    def handle_raw(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
            data = msg.get("data", msg)
        except (ValueError, AttributeError):
            self.callback("malformed", {})
            return
        self._last_msg = time.monotonic()
        k = parse_ws_kline(data) if isinstance(data, dict) and data.get("e") == "kline" else None
        if k:
            self.callback("kline", k)
            return
        q = parse_ws_book_ticker(data)
        if q:
            self.callback("quote", q)
        elif not (isinstance(data, dict) and data.get("e") == "kline"):
            self.callback("malformed", {})

    async def _run(self) -> None:
        import websockets
        backoff = 1.0
        while self._running:
            try:
                async with websockets.connect(self.url, ping_interval=20, ping_timeout=20) as ws:
                    backoff = 1.0
                    while self._running:
                        raw = await asyncio.wait_for(ws.recv(), timeout=self.stale_after_s)
                        self.handle_raw(raw)
            except Exception as exc:  # stale (timeout), disconnect, network
                if not self._running:
                    break
                logger.warning("Binance stream reconnecting after %s", type(exc).__name__)
                self.callback("reconnect", {})
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, self.max_backoff_s)
