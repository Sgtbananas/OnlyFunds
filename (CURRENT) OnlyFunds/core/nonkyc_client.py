"""NonKYC public market data for paper trading. Read-only: no keys, no signing, no account or order endpoints.

Only GET requests to the allowlisted public paths below are possible. Redirects are refused and environment proxies are
ignored. Pairs use the app's form (``BTCUSDT``) and are mapped to NonKYC's (``BTC_USDT``) from its own market list.
"""
from __future__ import annotations

import logging
import math
import re
import time
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import requests

from core.coinex_client import (INTERVAL_SECONDS, CandleDataError, MarketInfo, candle_clock, klines_to_frame,
                                refuse_future_candles)

BASE_URL = "https://api.nonkyc.io/api/v2"
TIMEOUT_S = 10
MAX_KLINES = 1000
RESOLUTION_MINUTES = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "12h": 720, "1d": 1440}
ASSUMED_FEE_RATE = 0.002       # conservative placeholder; paper settings supply the fee actually charged
# Stablecoins, pegged assets and wrapped copies: not useful as trend-trading markets.
PEGGED_BASES = {"USDT", "USDC", "DAI", "FDUSD", "TUSD", "USDP", "BUSD", "USDD", "USDE", "USDS", "USD1", "PYUSD", "FRAX",
                "GUSD", "LUSD", "EURC", "EURT", "PAXG", "XAUT", "WBTC", "WETH", "STETH", "BTCB", "BTCB2"}

_TICKER_ID = re.compile(r"[A-Z0-9]+_[A-Z0-9]+")     # BASE_QUOTE: exactly one separator, no empty side
_MARKET_NAME = re.compile(r"[A-Z0-9]+")
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
MIN_CANDLE_MS = 1_230_768_000_000      # 2009-01-01T00:00:00Z: also catches bar times sent in seconds
_BAR_FIELDS = ("time", "open", "high", "low", "close", "volume")

logger = logging.getLogger(__name__)


class NonKYCError(RuntimeError):
    """A public read failed or returned something unusable."""


def _kind(value: Any) -> str:
    """What an untrusted value is, without repeating its text."""
    if value is None:
        return "null"
    return f"{type(value).__name__} of length {len(value)}" if isinstance(value, (str, list, dict)) else type(value).__name__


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


def _plain_number(value: Any, where: str, field: str) -> float:
    """A JSON number or plain decimal string; never a boolean, null, container or non-finite value."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise NonKYCError(f"{where}: {field} is {type(value).__name__}, not a number")
    if isinstance(value, str) and not _DECIMAL.fullmatch(value):
        raise NonKYCError(f"{where}: {field} is not a plain decimal")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise NonKYCError(f"{where}: {field} is not finite")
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


def _allowed(path: str) -> bool:
    return path in ("/market/getlist", "/market/candles", "/market/orderbook", "/tickers") or (
        path.startswith("/ticker/") and path[len("/ticker/"):].replace("_", "").isalnum())


def pegged_markets(client: Any) -> set:
    """Market names whose base asset is a stablecoin or a pegged or wrapped copy."""
    return {name for name, info in client.get_markets().items()
            if str(getattr(info, "base_ccy", "")).upper() in PEGGED_BASES}


def _market_row(row: Any) -> Any:
    symbol = str(row.get("symbol", ""))
    if symbol.count("/") != 1:
        raise ValueError("not a base/quote market")
    base, quote = symbol.split("/")
    if not base or not quote:
        raise ValueError("empty asset name")
    name = base + quote
    is_open = bool(row.get("isActive")) and not any(row.get(k) for k in ("isPaused", "pauseBuys", "pauseSells"))
    # api_trading only marks the market as open for simulation. This client has no order path.
    return name, f"{base}_{quote}", MarketInfo(market=name, base_ccy=base, quote_ccy=quote,
                                               base_precision=int(row.get("quantityDecimals", 8)),
                                               quote_precision=int(row.get("priceDecimals", 8)),
                                               min_amount=float(row.get("minimumQuantity") or 0),
                                               maker_fee_rate=ASSUMED_FEE_RATE, taker_fee_rate=ASSUMED_FEE_RATE,
                                               status="online" if is_open else "paused", api_trading=is_open)


class NonKYCPublicClient:
    has_credentials = False
    venue = "nonkyc"
    range_max_bars = MAX_KLINES     # candle times one get_klines_range request may cover

    def __init__(self, session: Optional[requests.Session] = None):
        self.session = session or requests.Session()
        self.session.trust_env = False
        self._markets: Dict[str, MarketInfo] = {}
        self._symbols: Dict[str, str] = {}
        self._markets_ts = 0.0

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        if not _allowed(path):
            raise PermissionError(f"refusing non-allowlisted NonKYC path {path} (public market data only)")
        try:
            response = self.session.request("GET", BASE_URL + path, params=params, timeout=TIMEOUT_S,
                                            allow_redirects=False, headers={"Accept": "application/json",
                                                                            "User-Agent": "paper-market-data/1"})
        except requests.RequestException as exc:
            raise NonKYCError(f"NonKYC could not be reached ({type(exc).__name__})") from exc
        if response.status_code != 200:
            raise NonKYCError(f"NonKYC answered HTTP {response.status_code} for {path}")
        try:
            return response.json()
        except ValueError as exc:
            raise NonKYCError(f"NonKYC sent invalid JSON for {path}") from exc

    def get_markets(self, refresh: bool = False, ttl: float = 600.0) -> Dict[str, MarketInfo]:
        if refresh or not self._markets or time.time() - self._markets_ts > ttl:
            rows = self._get("/market/getlist")
            if not isinstance(rows, list):
                raise NonKYCError("NonKYC market list has an unexpected shape")
            markets, symbols, skipped = {}, {}, 0
            for row in rows:
                try:
                    name, symbol, info = _market_row(row)
                except (AttributeError, TypeError, ValueError):
                    skipped += 1
                    continue
                markets[name], symbols[name] = info, symbol
            if skipped:
                logger.warning("NonKYC market list: skipped %s unusable row(s)", skipped)
            if not markets:
                raise NonKYCError("NonKYC returned no markets")
            self._markets, self._symbols, self._markets_ts = markets, symbols, time.time()
        return self._markets

    def _symbol(self, market: str) -> str:
        if market not in self._symbols:
            self.get_markets()
        if market not in self._symbols:
            raise NonKYCError(f"Unknown NonKYC market {market}")
        return self._symbols[market]

    @staticmethod
    def _ticker(row: Any, where: str) -> Dict[str, Any]:
        """One validated ticker row. Errors start with ``where`` and describe bad text without repeating it."""
        if not isinstance(row, dict):
            raise NonKYCError(f"{where}: expected an object, got {_kind(row)}")
        for field in ("ticker_id", "last_price"):
            if field not in row:
                raise NonKYCError(f"{where}: {field} is missing")
        ident, price = row["ticker_id"], row["last_price"]
        if not isinstance(ident, str) or not _TICKER_ID.fullmatch(ident):
            raise NonKYCError(f"{where}: ticker_id is not BASE_QUOTE in capital letters and digits ({_kind(ident)})")
        if isinstance(price, bool) or not isinstance(price, (str, int, float)):
            raise NonKYCError(f"{where}: last_price is not a number ({_kind(price)})")
        try:
            number = float(price)
        except ValueError:
            number = None
        except OverflowError:
            number = math.inf
        if number is not None and not math.isfinite(number):
            raise NonKYCError(f"{where}: last_price is not finite ({_kind(price)})")
        if number is None or isinstance(price, str) and not _DECIMAL.fullmatch(price):
            raise NonKYCError(f"{where}: last_price is not a plain decimal number ({_kind(price)})")
        if number <= 0:
            raise NonKYCError(f"{where}: last_price is not above zero ({number!r})")
        return {"market": ident.replace("_", ""), "last": price,
                "value": row.get("target_volume", "0"), "bid": row.get("bid"), "ask": row.get("ask")}

    def get_tickers(self, markets: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if markets is not None and not isinstance(markets, list):
            raise NonKYCError(f"core.nonkyc_client.get_tickers: /tickers: markets must be None or a list, got {_kind(markets)}")
        for i, market in enumerate(markets or []):
            if not isinstance(market, str) or not _MARKET_NAME.fullmatch(market):
                raise NonKYCError(f"core.nonkyc_client.get_tickers: /tickers: markets[{i}] is not an app market name in "
                                  f"capital letters and digits ({_kind(market)})")
        rows = self._get("/tickers")
        if not isinstance(rows, list):
            raise NonKYCError("core.nonkyc_client.get_tickers: /tickers: NonKYC ticker list has an unexpected shape: "
                              f"expected a list, got {_kind(rows)}")
        wanted = set(markets) if markets else set()
        out: List[Dict[str, Any]] = []
        first_row: Dict[str, int] = {}
        # Every row is checked before filtering, so a filter cannot hide a malformed record.
        for i, row in enumerate(rows):
            where = f"core.nonkyc_client.get_tickers: /tickers row {i}"
            ticker = self._ticker(row, where)
            name, ident = ticker["market"], row["ticker_id"]
            # BT_CUSDT and BTC_USDT share one app name, so the name alone does not prove which market this is.
            listed = self._symbols.get(name)
            if listed is not None and ident != listed:
                raise NonKYCError(f"{where}: ticker_id {ident[:40]} is not the listed {listed}")
            # Without a list entry only an exact USDT quote is accepted; any other split is never guessed.
            base, quote = ident.split("_")
            if listed is None and quote != "USDT":
                raise NonKYCError(f"{where}: ticker_id base {base[:40]} quote {quote[:40]} cannot be verified without a "
                                  "market-list entry")
            if name in first_row:
                raise NonKYCError(f"{where}: ticker_id {ident[:40]} repeats the market name in row {first_row[name]}")
            first_row[name] = i
            out.append(ticker)
        absent = sorted(str(m) for m in wanted if m not in first_row)
        if absent:
            raise NonKYCError(f"core.nonkyc_client.get_tickers: /tickers: requested {', '.join(absent)} absent from "
                              f"{len(rows)} row(s)")
        if not rows:
            logger.warning("core.nonkyc_client.get_tickers: /tickers returned no rows")
        return [t for t in out if t["market"] in wanted] if wanted else out

    def get_ticker(self, market: str) -> Dict[str, Any]:
        symbol = self._symbol(market)
        row = self._get(f"/ticker/{symbol}")
        where = f"core.nonkyc_client.get_ticker: /ticker/{symbol}: NonKYC sent no usable price for {market}"
        ticker = self._ticker(row, where)
        if row["ticker_id"] != symbol:
            raise NonKYCError(f"{where}: ticker_id {row['ticker_id'][:40]} is not the requested {symbol}")
        return ticker

    def get_quote(self, market: str) -> SimpleNamespace:
        """Best bid, best ask and the size quoted at the ask. Refuses a missing or crossed book, so paper fills never
        use an invented price, and paper buys are capped to what was actually offered at that price."""
        book = self._get("/market/orderbook", {"symbol": self._symbol(market), "limit": 1})
        try:
            best_bid, best_ask = book["bids"][0], book["asks"][0]
            bid, ask, ask_qty = float(best_bid["price"]), float(best_ask["price"]), float(best_ask["quantity"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise NonKYCError(f"NonKYC has no two-sided quote for {market}") from exc
        if not all(math.isfinite(x) for x in (bid, ask, ask_qty)) or not 0 < bid < ask or ask_qty <= 0:
            raise NonKYCError(f"NonKYC quote for {market} is invalid")
        return SimpleNamespace(bid=bid, ask=ask, max_buy_qty=ask_qty)

    def get_klines(self, market: str, interval: str = "5m", limit: int = 500, drop_unclosed: bool = True,
                   now_ms: Optional[int] = None) -> pd.DataFrame:
        if interval not in RESOLUTION_MINUTES:
            raise ValueError(f"NonKYC does not offer {interval} candles; use one of {list(RESOLUTION_MINUTES)}")
        # One clock for the whole request. drop_unclosed=False may include the forming bar (attrs["completed_only"] is False);
        # a candle that opens after the clock is refused either way.
        context = f"core.nonkyc_client.get_klines: nonkyc {market} {interval}"
        now_ms = candle_clock(now_ms, context)
        limit = int(max(1, min(MAX_KLINES, limit)))
        step_s = INTERVAL_SECONDS[interval]
        doc = self._get("/market/candles", {"symbol": self._symbol(market), "resolution": RESOLUTION_MINUTES[interval],
                                            "from": now_ms // 1000 - (limit + 2) * step_s, "to": now_ms // 1000,
                                            "countBack": limit + 1})
        bars = doc.get("bars") if isinstance(doc, dict) else None
        if not isinstance(bars, list):
            raise NonKYCError(f"{context}: NonKYC candles for {market} have an unexpected shape: expected an object with a bars "
                              f"list, got {_kind(doc)} with bars {_kind(bars)}")
        # Only names are mapped here (time is created_at); missing fields and wrong-shaped rows are reported by the parser.
        names = {"time": "created_at", "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"}
        try:
            frame = klines_to_frame([{new: b[old] for old, new in names.items() if old in b} if isinstance(b, dict) else b
                                     for b in bars], context=context)
        except CandleDataError as exc:
            raise NonKYCError(f"{exc} (NonKYC candles for {market} are malformed)") from exc
        try:
            refuse_future_candles(frame, now_ms, context)
        except CandleDataError as exc:
            raise NonKYCError(str(exc)) from exc
        if drop_unclosed and not frame.empty:
            frame = frame[frame["created_at"] + step_s * 1000 <= now_ms].reset_index(drop=True)
        frame = frame.tail(limit).reset_index(drop=True)
        frame.attrs["completed_only"] = bool(drop_unclosed)
        return frame

    def get_klines_range(self, market: str, interval: str, start_ms: int, end_ms: int,
                         now_ms: Optional[int] = None) -> pd.DataFrame:
        """Completed candles opening from ``start_ms`` to ``end_ms`` inclusive, in one request of at most MAX_KLINES.

        Checked once against a real response (14 Dec 2026, BTCUSDT 1h, 6 candles: complete, in range, oldest first).
        This sends ``from`` one second before
        the first open time and ``to`` one second after the last (so inclusive and exclusive bounds select the same
        candles) with ``countBack`` equal to the number of candle times, and accepts only bars whose ``time`` is a
        millisecond open time inside the range, oldest first. A server that lets countBack take priority over ``from``,
        sends seconds, or answers with bars outside the range, malformed or unfinished bars or more bars than candle
        times is refused as a whole, so the gap stays. Fewer bars than candle times is a valid answer (a market with
        no trades in an interval has no bar): the absent candles stay absent (``attrs["range_complete"]``)."""
        if interval not in RESOLUTION_MINUTES:
            raise ValueError(f"NonKYC does not offer {interval} candles; use one of {list(RESOLUTION_MINUTES)}")
        now_ms = candle_clock(now_ms, f"core.nonkyc_client.get_klines_range: {market} {interval}")   # checked like every other clock (14 Dec review)
        where = f"NonKYC range candles {market} {interval} {start_ms}..{end_ms}"
        step_ms, count = _range_request(interval, start_ms, end_ms, now_ms, where)
        doc = self._get("/market/candles", {"symbol": self._symbol(market), "resolution": RESOLUTION_MINUTES[interval],
                                            "from": start_ms // 1000 - 1, "to": end_ms // 1000 + 1, "countBack": count})
        bars = doc.get("bars") if isinstance(doc, dict) else None
        if not isinstance(bars, list):
            raise NonKYCError(f"{where}: unexpected shape ({type(doc).__name__})")
        if len(bars) > count:
            raise NonKYCError(f"{where}: {len(bars)} bars for {count} candle times")
        candles: List[Dict[str, Any]] = []
        for i, bar in enumerate(bars):
            at = f"{where} bar {i}"
            if not isinstance(bar, dict) or any(k not in bar for k in _BAR_FIELDS):
                raise NonKYCError(f"{at}: not a bar with {', '.join(_BAR_FIELDS)}")
            opened = bar["time"]
            if isinstance(opened, bool) or not isinstance(opened, int):
                raise NonKYCError(f"{at}: time is {type(opened).__name__}, not whole milliseconds")
            at = f"{at} (time {opened})"
            if not start_ms <= opened <= end_ms or opened % step_ms:
                raise NonKYCError(f"{at}: outside the requested range or off the {interval} grid")
            if candles and opened <= candles[-1]["created_at"]:
                raise NonKYCError(f"{at}: not after the previous bar")
            if opened + step_ms > now_ms:
                raise NonKYCError(f"{at}: the candle has not closed at {now_ms}")
            o, h, l, c, v = (_plain_number(bar[k], at, k) for k in _BAR_FIELDS[1:])
            problem = _candle_problem(o, h, l, c, (v,))
            if problem:
                raise NonKYCError(f"{at}: {problem}")
            candles.append({"created_at": opened, "open": o, "high": h, "low": l, "close": c, "volume": v})
        frame = klines_to_frame(candles)
        frame.attrs.update(venue=self.venue, market=market, interval=interval, range_start_ms=start_ms,
                           range_end_ms=end_ms, range_complete=len(frame) == count)
        return frame
