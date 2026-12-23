"""Binance public market data for paper trading. Read-only: no keys, no signing, no account or order endpoints.

Only GET requests to the allowlisted public paths below are possible. Redirects are refused and environment proxies are
ignored. Candles, last prices and quotes all come from Binance spot, so they are never mixed with another venue's prices.
"""
from __future__ import annotations

import logging
import math
import re
import time
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import requests

from core.coinex_client import (INTERVAL_SECONDS, CandleDataError, MarketInfo, candle_clock, describe_kind, klines_to_frame,
                                refuse_future_candles)

BASE_URL = "https://api.binance.com/api/v3"
TIMEOUT_S = 10
MAX_KLINES = 1000
INTERVALS = ("5m", "15m", "30m", "1h", "4h", "1d")
ASSUMED_FEE_RATE = 0.002       # conservative placeholder; paper settings supply the fee actually charged
DEFAULT_MIN_NOTIONAL = 5.0
MAX_LOGGED_ROWS = 10           # unusable ticker rows spelled out in one warning; the rest are counted
ALLOWED_PATHS = frozenset({"/exchangeInfo", "/klines", "/depth", "/ticker/24hr", "/ticker/price"})
MIN_CANDLE_MS = 1_230_768_000_000      # 2009-01-01T00:00:00Z: no candle of this venue opens earlier
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")

logger = logging.getLogger(__name__)


class BinanceMarketError(RuntimeError):
    """A public read failed or returned something unusable."""


def _range_request(interval: str, start_ms: Any, end_ms: Any, now_ms: int, where: str) -> Tuple[int, int]:
    """(interval in ms, number of candle times) for a completed, grid-aligned range of at most MAX_KLINES candles."""
    step_ms = INTERVAL_SECONDS[interval] * 1000
    for name, value in (("start_ms", start_ms), ("end_ms", end_ms)):
        if isinstance(value, bool) or not isinstance(value, int) or value % step_ms or value < MIN_CANDLE_MS:
            raise ValueError(f"{where}: {name} {value!r} is not a candle open time on the {interval} grid")
    if end_ms < start_ms:
        raise ValueError(f"{where}: end_ms is before start_ms")
    count = (end_ms - start_ms) // step_ms + 1
    if count > MAX_KLINES:
        raise ValueError(f"{where}: {count} candle times exceed one request ({MAX_KLINES})")
    if end_ms + step_ms > now_ms:
        raise ValueError(f"{where}: the last candle has not closed at {now_ms}")
    return step_ms, count


def _plain_ms(value: Any, where: str, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BinanceMarketError(f"{where}: {field} is {type(value).__name__}, not whole milliseconds")
    return value


def _plain_number(value: Any, where: str, field: str) -> float:
    """A JSON number or plain decimal string; never a boolean, null, container or non-finite value."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise BinanceMarketError(f"{where}: {field} is {type(value).__name__}, not a number")
    if isinstance(value, str) and not _DECIMAL.fullmatch(value):
        raise BinanceMarketError(f"{where}: {field} is not a plain decimal")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise BinanceMarketError(f"{where}: {field} is not finite")
    return number


def _candle_problem(o: float, h: float, l: float, c: float, volumes: Iterable[float]) -> Optional[str]:
    if min(o, h, l, c) <= 0:
        return "a price is not above zero"
    if any(v < 0 for v in volumes):
        return "a volume is negative"
    if h < max(o, l, c):
        return "high is below open, low or close"
    if l > min(o, c):
        return "low is above open or close"
    return None


def _ticker_row(row: Any, where: str) -> Dict[str, Any]:
    """One checked 24h ticker row. The venue's own decimal strings are kept; anything unusable raises BinanceMarketError."""
    if not isinstance(row, dict):
        raise BinanceMarketError(f"{where}: expected an object, got {type(row).__name__}")
    symbol = row.get("symbol")
    if not isinstance(symbol, str) or not symbol.strip():
        raise BinanceMarketError(f"{where}: symbol is not a non-empty string ({type(symbol).__name__})")
    where = f"{where} ({symbol[:40]})"
    last = row.get("lastPrice")
    if _plain_number(last, where, "lastPrice") <= 0:
        raise BinanceMarketError(f"{where}: lastPrice {str(last)[:40]} is not above zero")
    for field in ("quoteVolume", "bidPrice", "askPrice"):
        value = row.get(field)
        if value is not None and _plain_number(value, where, field) < 0:
            raise BinanceMarketError(f"{where}: {field} {str(value)[:40]} is negative")
    volume = row.get("quoteVolume")
    return {"market": symbol, "last": last, "value": "0" if volume is None else volume, "bid": row.get("bidPrice"),
            "ask": row.get("askPrice")}


def _decimals(step: Any) -> int:
    value = Decimal(str(step))
    if value <= 0:
        raise ValueError("step must be positive")
    return max(0, -value.normalize().as_tuple().exponent)


def _plain_text(value: Any, where: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BinanceMarketError(f"{where}: {field} is not a non-empty string ({type(value).__name__})")
    return value


def _market_row(row: Dict[str, Any], where: str = "market row"):
    """One checked /exchangeInfo symbol row as (MarketInfo, minimum notional); anything unusable raises."""
    if not isinstance(row, dict):
        raise BinanceMarketError(f"{where}: expected an object, got {type(row).__name__}")
    name = _plain_text(row.get("symbol"), where, "symbol")
    where = f"{where} ({name[:40]})"
    base = _plain_text(row.get("baseAsset"), where, "baseAsset")
    quote = _plain_text(row.get("quoteAsset"), where, "quoteAsset")
    filters = {f.get("filterType"): f for f in row.get("filters", [])}
    lot, price = filters["LOT_SIZE"], filters["PRICE_FILTER"]
    notional = filters.get("NOTIONAL") or filters.get("MIN_NOTIONAL") or {}
    min_qty = _plain_number(lot.get("minQty"), where, "minQty")
    if min_qty < 0:
        raise BinanceMarketError(f"{where}: minQty {str(lot.get('minQty'))[:40]} is negative")
    raw_notional = notional.get("minNotional")
    if raw_notional is None or raw_notional == "":
        minimum = DEFAULT_MIN_NOTIONAL
    else:
        minimum = _plain_number(raw_notional, where, "minNotional")
        if minimum < 0:
            raise BinanceMarketError(f"{where}: minNotional {str(raw_notional)[:40]} is negative")
    is_open = row.get("status") == "TRADING" and bool(row.get("isSpotTradingAllowed", True))
    info = MarketInfo(market=name, base_ccy=base, quote_ccy=quote,
                      base_precision=_decimals(lot["stepSize"]), quote_precision=_decimals(price["tickSize"]),
                      min_amount=min_qty, maker_fee_rate=ASSUMED_FEE_RATE, taker_fee_rate=ASSUMED_FEE_RATE,
                      status="online" if is_open else "paused", api_trading=is_open)
    return info, minimum


class BinanceMarketClient:
    has_credentials = False
    venue = "binance"
    range_max_bars = MAX_KLINES     # candle times one get_klines_range request may cover

    def __init__(self, session: Optional[requests.Session] = None):
        self.session = session or requests.Session()
        self.session.trust_env = False
        self._markets: Dict[str, MarketInfo] = {}
        self._min_notional: Dict[str, float] = {}
        self._markets_ts = 0.0

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        if path not in ALLOWED_PATHS:
            raise PermissionError(f"refusing non-allowlisted Binance path {path} (public market data only)")
        try:
            response = self.session.request("GET", BASE_URL + path, params=params, timeout=TIMEOUT_S,
                                            allow_redirects=False, headers={"Accept": "application/json",
                                                                            "User-Agent": "paper-market-data/1"})
        except requests.RequestException as exc:
            raise BinanceMarketError(f"Binance could not be reached ({type(exc).__name__})") from exc
        if response.status_code != 200:
            raise BinanceMarketError(f"Binance answered HTTP {response.status_code} for {path}")
        try:
            return response.json()
        except ValueError as exc:
            raise BinanceMarketError(f"Binance sent invalid JSON for {path}") from exc

    def get_markets(self, refresh: bool = False, ttl: float = 600.0) -> Dict[str, MarketInfo]:
        if refresh or not self._markets or time.time() - self._markets_ts > ttl:
            doc = self._get("/exchangeInfo", {"permissions": "SPOT"})
            rows = doc.get("symbols") if isinstance(doc, dict) else None
            if not isinstance(rows, list):
                raise BinanceMarketError("Binance market list has an unexpected shape")
            markets, minimums, problems = {}, {}, []
            for i, row in enumerate(rows):
                try:
                    info, minimum = _market_row(row, f"row {i}")
                except BinanceMarketError as exc:
                    problems.append(str(exc))
                    continue
                except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
                    name = row.get("symbol") if isinstance(row, dict) else None
                    problems.append(f"row {i} ({str(name)[:40]}): {type(exc).__name__} {str(exc)[:80]}")
                    continue
                markets[info.market], minimums[info.market] = info, minimum
            if problems:
                more = len(problems) - MAX_LOGGED_ROWS
                logger.warning("core.binance_market_client.get_markets: /exchangeInfo left out %s of %s row(s) as "
                               "unusable: %s%s", len(problems), len(rows), "; ".join(problems[:MAX_LOGGED_ROWS]),
                               f"; and {more} more" if more > 0 else "")
            if not markets:
                raise BinanceMarketError("Binance returned no markets")
            self._markets, self._min_notional, self._markets_ts = markets, minimums, time.time()
        return self._markets

    def minimum_notional(self, pairs: Optional[Iterable[str]] = None) -> float:
        """The largest venue minimum among ``pairs``, so a paper order is never smaller than the venue would accept."""
        self.get_markets()
        names = list(pairs) if pairs else [m for m, i in self._markets.items() if i.quote_ccy == "USDT"]
        return max([self._min_notional.get(n, DEFAULT_MIN_NOTIONAL) for n in names] or [DEFAULT_MIN_NOTIONAL])

    def get_tickers(self, markets: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """24h tickers with a usable price. Binance lists inactive pairs at price zero, so an unusable row is left out and
        logged instead of losing the whole list; a requested market without a usable row, or no usable row at all, raises.
        markets=None means every market; an empty list selects none."""
        where = "core.binance_market_client.get_tickers: /ticker/24hr"
        rows = self._get("/ticker/24hr")
        if not isinstance(rows, list):
            raise BinanceMarketError(f"{where}: Binance ticker list has an unexpected shape: expected a list, got "
                                     f"{type(rows).__name__}")
        out: List[Dict[str, Any]] = []
        problems: List[str] = []
        for i, row in enumerate(rows):
            try:
                out.append(_ticker_row(row, f"row {i}"))
            except BinanceMarketError as exc:
                problems.append(str(exc))
        if problems:
            more = len(problems) - MAX_LOGGED_ROWS
            logger.warning("%s: left out %s of %s row(s) as unusable: %s%s", where, len(problems), len(rows),
                           "; ".join(problems[:MAX_LOGGED_ROWS]), f"; and {more} more" if more > 0 else "")
        if not out:
            raise BinanceMarketError(f"{where}: no usable ticker in {len(rows)} row(s)")
        if markets is None:
            return out
        wanted = set(markets)
        absent = sorted(str(m) for m in wanted - {t["market"] for t in out})
        if absent:
            raise BinanceMarketError(f"{where}: no usable ticker for requested {', '.join(absent)} in {len(rows)} row(s)")
        return [t for t in out if t["market"] in wanted]

    def get_ticker(self, market: str) -> Dict[str, Any]:
        where = f"core.binance_market_client.get_ticker: /ticker/price: Binance sent no usable price for {market}"
        row = self._get("/ticker/price", {"symbol": market})
        if not isinstance(row, dict):
            raise BinanceMarketError(f"{where}: expected an object, got {describe_kind(row)}")
        if row.get("symbol") != market:
            raise BinanceMarketError(f"{where}: the reply is for symbol {str(row.get('symbol'))[:40]!r}")
        last = row.get("price")
        if _plain_number(last, where, "price") <= 0:
            raise BinanceMarketError(f"{where}: price {str(last)[:40]} is not above zero")
        return {"market": market, "last": last}

    def get_quote(self, market: str) -> SimpleNamespace:
        """Best bid, best ask and the size quoted at the ask. A missing or crossed book is refused."""
        where = f"core.binance_market_client.get_quote: /depth {market}"
        book = self._get("/depth", {"symbol": market, "limit": 5})
        if not isinstance(book, dict):
            raise BinanceMarketError(f"{where}: Binance has no two-sided quote: expected an object, got {describe_kind(book)}")
        levels = {}
        for side in ("bids", "asks"):
            rows = book.get(side)
            if not isinstance(rows, list) or not rows or not isinstance(rows[0], list) or len(rows[0]) < 2:
                raise BinanceMarketError(f"{where}: Binance has no two-sided quote: best {side[:-1]} is not a "
                                         f"[price, size] list ({describe_kind(rows[0] if isinstance(rows, list) and rows else rows)})")
            levels[side] = (_plain_number(rows[0][0], where, f"best {side[:-1]} price"),
                            _plain_number(rows[0][1], where, f"best {side[:-1]} size"))
        (bid, bid_qty), (ask, ask_qty) = levels["bids"], levels["asks"]
        if not 0 < bid < ask or bid_qty <= 0 or ask_qty <= 0:
            raise BinanceMarketError(f"{where}: Binance quote is invalid: bid {bid} x {bid_qty}, ask {ask} x {ask_qty}")
        return SimpleNamespace(bid=bid, ask=ask, max_buy_qty=ask_qty)

    def get_klines(self, market: str, interval: str = "5m", limit: int = 500, drop_unclosed: bool = True,
                   now_ms: Optional[int] = None) -> pd.DataFrame:
        if interval not in INTERVALS:
            raise ValueError(f"unsupported Binance interval {interval}; use one of {list(INTERVALS)}")
        # One clock for the whole request. drop_unclosed=False may include the forming bar (attrs["completed_only"] is False);
        # a candle that opens after the clock is refused either way.
        context = f"core.binance_market_client.get_klines: binance {market} {interval}"
        now_ms = candle_clock(now_ms, context)
        limit = int(max(1, min(MAX_KLINES, limit)))
        rows = self._get("/klines", {"symbol": market, "interval": interval, "limit": min(MAX_KLINES, limit + 1)})
        if not isinstance(rows, list):
            raise BinanceMarketError(f"{context}: Binance candles for {market} have an unexpected shape: expected a list, got "
                                     f"{describe_kind(rows)}")
        for i, r in enumerate(rows):
            if not isinstance(r, list) or len(r) < 8:
                raise BinanceMarketError(f"{context} row {i}: Binance candles for {market} are malformed: expected a list of at "
                                         f"least 8 values, got {describe_kind(r)}")
        try:
            frame = klines_to_frame([{"created_at": r[0], "open": r[1], "high": r[2], "low": r[3], "close": r[4],
                                      "volume": r[5], "value": r[7]} for r in rows], context=context)
        except CandleDataError as exc:
            raise BinanceMarketError(f"{exc} (Binance candles for {market} are malformed)") from exc
        try:
            refuse_future_candles(frame, now_ms, context)
        except CandleDataError as exc:
            raise BinanceMarketError(str(exc)) from exc
        if drop_unclosed and not frame.empty:
            frame = frame[frame["created_at"] + INTERVAL_SECONDS[interval] * 1000 <= now_ms].reset_index(drop=True)
        frame = frame.tail(limit).reset_index(drop=True)
        frame.attrs["completed_only"] = bool(drop_unclosed)
        return frame

    def get_klines_range(self, market: str, interval: str, start_ms: int, end_ms: int,
                         now_ms: Optional[int] = None) -> pd.DataFrame:
        """Completed candles opening from ``start_ms`` to ``end_ms`` inclusive, in one request of at most MAX_KLINES.

        Binance range semantics relied on: startTime and endTime bound the open time inclusively, rows come oldest
        first, and each row's close time is its open time plus the interval less 1 ms. A row that breaks any of these,
        a malformed or unfinished candle, more rows than candle times or an unexpected shape refuses the whole response.
        Fewer rows than candle times is a valid answer: the absent candles stay absent (``attrs["range_complete"]``)."""
        if interval not in INTERVALS:
            raise ValueError(f"unsupported Binance interval {interval}; use one of {list(INTERVALS)}")
        now_ms = candle_clock(now_ms, f"core.binance_market_client.get_klines_range: {market} {interval}")   # checked like every other clock (14 Dec review)
        where = f"Binance range candles {market} {interval} {start_ms}..{end_ms}"
        step_ms, count = _range_request(interval, start_ms, end_ms, now_ms, where)
        rows = self._get("/klines", {"symbol": market, "interval": interval, "startTime": start_ms, "endTime": end_ms,
                                     "limit": count})
        if not isinstance(rows, list):
            raise BinanceMarketError(f"{where}: unexpected shape ({type(rows).__name__})")
        if len(rows) > count:
            raise BinanceMarketError(f"{where}: {len(rows)} rows for {count} candle times")
        candles: List[Dict[str, Any]] = []
        for i, row in enumerate(rows):
            at = f"{where} row {i}"
            if not isinstance(row, list) or len(row) != 12:
                raise BinanceMarketError(f"{at}: not a 12-field kline ({type(row).__name__})")
            opened, closed = _plain_ms(row[0], at, "open time"), _plain_ms(row[6], at, "close time")
            at = f"{at} (open {opened})"
            if not start_ms <= opened <= end_ms or opened % step_ms:
                raise BinanceMarketError(f"{at}: outside the requested range or off the {interval} grid")
            if candles and opened <= candles[-1]["created_at"]:
                raise BinanceMarketError(f"{at}: not after the previous row")
            if closed != opened + step_ms - 1:
                raise BinanceMarketError(f"{at}: close time {closed} is not the open time plus {interval} less 1 ms")
            if opened + step_ms > now_ms:
                raise BinanceMarketError(f"{at}: the candle has not closed at {now_ms}")
            o, h, l, c, v, q = (_plain_number(row[k], at, name) for k, name in
                                ((1, "open"), (2, "high"), (3, "low"), (4, "close"), (5, "volume"), (7, "quote volume")))
            problem = _candle_problem(o, h, l, c, (v, q))
            if problem:
                raise BinanceMarketError(f"{at}: {problem}")
            candles.append({"created_at": opened, "open": o, "high": h, "low": l, "close": c, "volume": v, "value": q})
        frame = klines_to_frame(candles)
        frame.attrs.update(venue=self.venue, market=market, interval=interval, range_start_ms=start_ms,
                           range_end_ms=end_ms, range_complete=len(frame) == count)
        return frame
