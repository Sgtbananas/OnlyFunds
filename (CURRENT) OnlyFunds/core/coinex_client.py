"""CoinEx Spot API v2 client.

Implemented from the official docs (https://docs.coinex.com/api/v2):
- Base URL ``https://api.coinex.com/v2``; envelope ``{"code", "data", "message"}``,
  ``code == 0`` is success.
- Signing: ``HMAC-SHA256(secret, METHOD + request_path(with /v2 and query) + body + timestamp_ms)``,
  lowercase hex, sent as ``X-COINEX-KEY`` / ``X-COINEX-SIGN`` / ``X-COINEX-TIMESTAMP``.
- Public: GET /spot/market, /spot/ticker, /spot/kline, /spot/depth.
- Private: GET /assets/spot/balance, POST /spot/order, POST /spot/cancel-order,
  GET /spot/order-status.

Safety:
- Order placement and cancellation raise ``TradingLockedError`` while the global
  code constant ``core.trade_execution.LIVE_TRADING_LOCKED`` is True, whatever the
  client's ``allow_trading`` flag says. Unlocking needs both a code change to that
  constant and ``allow_trading=True``; the OF2 app does neither.
- While the global lock is on, every non-GET request is refused before anything is
  sent, so the order endpoints cannot be reached through ``_request`` either.
- Order placement is never retried automatically. A network failure while
  placing an order raises ``OrderStateUnknown`` so the caller reconciles
  instead of risking a duplicate order.
- API secrets are never logged or included in ``repr``.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import numbers
import os
import re
import threading
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

import pandas as pd
import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://api.coinex.com"
API_PREFIX = "/v2"

# Interval names used across OF2 -> CoinEx kline "period" values.
INTERVAL_MAP = {
    "1m": "1min", "3m": "3min", "5m": "5min", "15m": "15min", "30m": "30min",
    "1h": "1hour", "2h": "2hour", "4h": "4hour", "6h": "6hour", "12h": "12hour",
    "1d": "1day", "3d": "3day", "1w": "1week",
}
INTERVAL_SECONDS = {
    "1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "2h": 7200,
    "4h": 14400, "6h": 21600, "12h": 43200, "1d": 86400, "3d": 259200, "1w": 604800,
}
MAX_KLINE_LIMIT = 1000
DEPTH_LIMITS = (5, 10, 20, 50)

# Codes that are safe to retry for idempotent (read) requests.
RETRYABLE_CODES = {3008, 4001, 4002, 4213}
RATE_LIMIT_CODE = 4213


class CoinExError(Exception):
    def __init__(self, code: Optional[int], message: str, http_status: Optional[int] = None):
        super().__init__(f"CoinEx error {code}: {message}")
        self.code = code
        self.message = message
        self.http_status = http_status


class CoinExRateLimitError(CoinExError):
    pass


class CoinExAuthError(CoinExError):
    pass


class CoinExNetworkError(CoinExError):
    pass


class OrderStateUnknown(CoinExError):
    """Order request was sent but no reliable response was received."""


class TradingLockedError(RuntimeError):
    """Raised whenever code tries to place or cancel a real order while locked."""


AUTH_ERROR_CODES = {4005, 4006, 4007, 4008, 4010, 4011, 4017}


MAX_LOGGED_MARKETS = 10        # unusable market rows spelled out in one warning; the rest are counted
MAX_PRECISION = 30             # decimal places; more than this is not a real market


def _market_number(row: Dict[str, Any], field: str) -> float:
    """A finite number >= 0 from a /spot/market row. Raises ValueError naming the market and field; nothing is defaulted."""
    where = f"core.coinex_client.MarketInfo.from_api: market {str(row.get('market'))[:20]!r}"
    if row.get(field) is None:
        raise ValueError(f"{where}: {field} is missing")
    try:
        number = _candle_number(row[field], where, field)
    except CandleDataError as exc:
        raise ValueError(str(exc)) from exc
    if number < 0:
        raise ValueError(f"{where}: {field} {number!r} is negative")
    return number


def _market_precision(row: Dict[str, Any], field: str) -> int:
    number = _market_number(row, field)
    if number != int(number) or number > MAX_PRECISION:
        raise ValueError(f"core.coinex_client.MarketInfo.from_api: market {str(row.get('market'))[:20]!r}: {field} "
                         f"{number!r} is not a whole number from 0 to {MAX_PRECISION}")
    return int(number)


@dataclass(frozen=True)
class MarketInfo:
    market: str
    base_ccy: str
    quote_ccy: str
    base_precision: int
    quote_precision: int
    min_amount: float
    maker_fee_rate: float
    taker_fee_rate: float
    status: str
    api_trading: bool

    @property
    def tradable(self) -> bool:
        return self.status == "online" and self.api_trading

    def floor_amount(self, amount: float) -> float:
        """Round an order amount *down* to the market's base precision."""
        q = 10 ** self.base_precision
        return math.floor(amount * q + 1e-9) / q

    def round_price(self, price: float) -> float:
        return round(price, self.quote_precision)

    @classmethod
    def from_api(cls, d: Dict[str, Any]) -> "MarketInfo":
        """One checked /spot/market row. A missing or malformed number raises ValueError; a real zero is kept."""
        market = d.get("market")
        if not isinstance(market, str) or not market.strip():
            raise ValueError(f"core.coinex_client.MarketInfo.from_api: market is not a name ({describe_kind(market)})")
        return cls(
            market=market,
            base_ccy=d.get("base_ccy", ""),
            quote_ccy=d.get("quote_ccy", ""),
            base_precision=_market_precision(d, "base_ccy_precision"),
            quote_precision=_market_precision(d, "quote_ccy_precision"),
            min_amount=_market_number(d, "min_amount"),
            maker_fee_rate=_market_number(d, "maker_fee_rate"),
            taker_fee_rate=_market_number(d, "taker_fee_rate"),
            status=str(d.get("status", "")),
            api_trading=bool(d.get("is_api_trading_available", False)),
        )


def sign_request(secret: str, method: str, request_path: str, body: str, timestamp_ms: str) -> str:
    prepared = f"{method.upper()}{request_path}{body}{timestamp_ms}"
    return hmac.new(secret.encode("latin-1"), prepared.encode("latin-1"), hashlib.sha256).hexdigest().lower()


def live_trading_locked() -> bool:
    """The global lock (core.trade_execution.LIVE_TRADING_LOCKED). Imported lazily, because trade_execution imports
    this module; if it cannot be read for any reason the answer is "locked" (fail closed)."""
    try:
        from core import trade_execution
        return trade_execution.LIVE_TRADING_LOCKED is not False
    except Exception:
        return True


class CoinExClient:
    def __init__(self, api_key: Optional[str] = None, api_secret: Optional[str] = None,
                 session: Optional[requests.Session] = None, timeout: float = 10.0,
                 max_retries: int = 3, backoff: float = 0.5, min_interval: float = 0.05,
                 allow_trading: bool = False, base_url: str = BASE_URL):
        self._key = api_key if api_key is not None else os.getenv("COINEX_API_KEY", "")
        self._secret = api_secret if api_secret is not None else (
            os.getenv("COINEX_API_SECRET", "") or os.getenv("COINEX_SECRET_KEY", ""))
        self.session = session or requests.Session()
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self.backoff = backoff
        self.min_interval = min_interval
        self.allow_trading = bool(allow_trading)
        self.base_url = base_url.rstrip("/")
        self._lock = threading.Lock()
        self._last_call = 0.0
        self._markets: Dict[str, MarketInfo] = {}
        self._markets_ts = 0.0
        self.time_offset_ms: Optional[int] = None  # server_time - local_time, set by sync_time()

    def __repr__(self) -> str:
        return f"CoinExClient(has_credentials={self.has_credentials}, allow_trading={self.allow_trading})"

    @property
    def has_credentials(self) -> bool:
        return bool(self._key and self._secret)

    # ------------------------------------------------------------------ core
    def _throttle(self) -> None:
        with self._lock:
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    def _build(self, method: str, path: str, params: Optional[Dict], body: Optional[Dict], signed: bool):
        request_path = API_PREFIX + path
        if params:
            request_path += "?" + urlencode({k: v for k, v in params.items() if v is not None})
        body_str = json.dumps(body, separators=(",", ":")) if body is not None else ""
        headers = {"Content-Type": "application/json; charset=utf-8", "Accept": "application/json"}
        if signed:
            if not self.has_credentials:
                raise CoinExAuthError(None, "API credentials not configured (set COINEX_API_KEY / COINEX_API_SECRET)")
            if self.time_offset_ms is None:
                self.sync_time()
            ts = str(int(time.time() * 1000) + (self.time_offset_ms or 0))
            headers["X-COINEX-KEY"] = self._key
            headers["X-COINEX-TIMESTAMP"] = ts
            headers["X-COINEX-SIGN"] = sign_request(self._secret, method, request_path, body_str, ts)
        return self.base_url + request_path, body_str, headers

    def _parse(self, resp) -> Any:
        if resp.status_code != 200:
            # Gateway errors come back as HTML; keep only the <title> text.
            m = re.search(r"<title>(.*?)</title>", resp.text or "", re.I | re.S)
            detail = m.group(1).strip() if m else (resp.text or "")[:200]
            raise CoinExError(None, f"HTTP {resp.status_code} from CoinEx gateway: {detail}", resp.status_code)
        try:
            payload = resp.json()
        except ValueError:
            raise CoinExError(None, f"Non-JSON response: {resp.text[:200]}", resp.status_code)
        if not isinstance(payload, dict):
            raise CoinExError(None, f"core.coinex_client._parse: response expected an object, got {describe_kind(payload)}",
                              resp.status_code)
        code = payload.get("code")
        if code != 0:
            msg = str(payload.get("message", ""))
            if code == RATE_LIMIT_CODE:
                raise CoinExRateLimitError(code, msg, resp.status_code)
            if code in AUTH_ERROR_CODES:
                raise CoinExAuthError(code, msg, resp.status_code)
            raise CoinExError(code, msg, resp.status_code)
        return payload.get("data")

    def _request(self, method: str, path: str, params: Optional[Dict] = None, body: Optional[Dict] = None,
                 signed: bool = False, retry: bool = True) -> Any:
        if method.upper() != "GET" and live_trading_locked():
            raise TradingLockedError(f"{method} {path} refused: live trading is locked; only GET requests are allowed.")
        attempts = self.max_retries if retry else 1
        last_exc: Optional[Exception] = None
        for attempt in range(attempts):
            url, body_str, headers = self._build(method, path, params, body, signed)
            self._throttle()
            try:
                resp = self.session.request(method, url, data=body_str or None, headers=headers,
                                            timeout=self.timeout)
            except requests.RequestException as exc:
                last_exc = CoinExNetworkError(None, f"{type(exc).__name__}: {exc}")
                logger.warning("CoinEx %s %s network error (attempt %d/%d): %s",
                               method, path, attempt + 1, attempts, type(exc).__name__)
            else:
                try:
                    return self._parse(resp)
                except CoinExError as exc:
                    retryable = (exc.code in RETRYABLE_CODES) or (exc.http_status in (429, 502, 503, 504))
                    if not retryable:
                        raise
                    last_exc = exc
                    logger.warning("CoinEx %s %s retryable error %s (attempt %d/%d)",
                                   method, path, exc.code, attempt + 1, attempts)
            if attempt + 1 < attempts:
                time.sleep(self.backoff * (2 ** attempt))
        assert last_exc is not None
        raise last_exc

    # ---------------------------------------------------------------- public
    def get_markets(self, refresh: bool = False, ttl: float = 600.0) -> Dict[str, MarketInfo]:
        if refresh or not self._markets or time.time() - self._markets_ts > ttl:
            where = "core.coinex_client.CoinExClient.get_markets: /spot/market"
            data = self._request("GET", "/spot/market") or []
            if not isinstance(data, list):
                raise CoinExError(None, f"{where}: expected a list, got {describe_kind(data)}")
            markets, problems = {}, []
            for i, row in enumerate(data):
                try:
                    if not isinstance(row, dict):
                        raise ValueError(f"expected an object, got {describe_kind(row)}")
                    info = MarketInfo.from_api(row)
                except ValueError as exc:
                    problems.append(f"row {i}: {exc}")
                    continue
                markets[info.market] = info
            if problems:
                more = len(problems) - MAX_LOGGED_MARKETS
                logger.warning("%s: skipped %s of %s row(s) as unusable: %s%s", where, len(problems), len(data),
                               "; ".join(problems[:MAX_LOGGED_MARKETS]), f"; and {more} more" if more > 0 else "")
                if not markets:
                    raise CoinExError(None, f"{where}: no usable market in {len(data)} row(s); first problem: {problems[0]}")
            self._markets = markets
            self._markets_ts = time.time()
        return self._markets

    def get_market(self, market: str) -> MarketInfo:
        markets = self.get_markets()
        if market not in markets:
            raise CoinExError(None, f"Unknown market {market}")
        return markets[market]

    def get_tickers(self, markets: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        params = {"market": ",".join(markets)} if markets else None
        return self._request("GET", "/spot/ticker", params=params) or []

    def get_ticker(self, market: str) -> Dict[str, Any]:
        data = self.get_tickers([market])
        if not data:
            raise CoinExError(None, f"No ticker for {market}")
        return data[0]

    def get_klines(self, market: str, interval: str = "5m", limit: int = 500,
                   drop_unclosed: bool = True, now_ms: Optional[int] = None) -> pd.DataFrame:
        """OHLCV candles, oldest first, with a UTC ``timestamp`` column.

        ``drop_unclosed`` removes the still-forming last candle so decisions
        are made only on completed bars. ``drop_unclosed=False`` is for display and research: the last bar may
        still be forming and ``attrs["completed_only"]`` is False. A candle that opens after the clock
        (``now_ms``, captured before the request) is always refused.
        """
        if interval not in INTERVAL_MAP:
            raise ValueError(f"Unsupported interval {interval}; use one of {list(INTERVAL_MAP)}")
        context = f"core.coinex_client.get_klines: coinex {market} {interval}"
        now_ms = candle_clock(now_ms, context)
        limit = int(max(1, min(MAX_KLINE_LIMIT, limit)))
        data = self._request("GET", "/spot/kline",
                             params={"market": market, "period": INTERVAL_MAP[interval], "limit": limit})
        try:
            df = klines_to_frame(data, context=context)
            refuse_future_candles(df, now_ms, context)
        except CandleDataError as exc:
            raise CoinExError(None, str(exc)) from exc
        if drop_unclosed and not df.empty:
            close_ms = df["created_at"] + INTERVAL_SECONDS[interval] * 1000
            df = df[close_ms <= now_ms].reset_index(drop=True)
        df.attrs["completed_only"] = bool(drop_unclosed)
        return df

    def get_depth(self, market: str, limit: int = 20, interval: str = "0") -> Dict[str, Any]:
        if limit not in DEPTH_LIMITS:
            raise ValueError(f"depth limit must be one of {DEPTH_LIMITS}")
        return self._request("GET", "/spot/depth", params={"market": market, "limit": limit, "interval": interval})

    # --------------------------------------------------------------- private
    def get_spot_balance(self) -> Dict[str, Dict[str, float]]:
        """Available and frozen amount per currency. An empty list means no balances; any malformed row refuses the whole reply."""
        return _validated_balances(self._request("GET", "/assets/spot/balance", signed=True))

    def sync_time(self) -> int:
        """Measure the clock offset against GET /time (signed requests are only valid for 5 s by default)."""
        t0 = time.time()
        try:
            data = self._request("GET", "/time") or {}
            server_ms = int(data["timestamp"])
        except (CoinExError, KeyError, TypeError, ValueError) as exc:
            logger.warning("CoinEx time sync failed (%s); using local clock", exc)
            self.time_offset_ms = 0
            return 0
        local_mid_ms = int((t0 + time.time()) / 2 * 1000)
        self.time_offset_ms = server_ms - local_mid_ms
        if abs(self.time_offset_ms) > 2000:
            logger.warning("Local clock differs from CoinEx by %d ms", self.time_offset_ms)
        return self.time_offset_ms

    def get_maintenance(self) -> Any:
        """GET /maintain/info (public): scheduled or ongoing maintenance windows."""
        return self._request("GET", "/maintain/info")

    def get_pending_orders(self, market: Optional[str] = None, client_id: Optional[str] = None,
                           side: Optional[str] = None, page: int = 1, limit: int = 100) -> List[Dict[str, Any]]:
        """Read-only. The only documented way to find an unfilled order by client_id (reconciliation)."""
        params = {"market": market, "market_type": "SPOT", "side": side, "client_id": client_id,
                  "page": page, "limit": limit}
        return self._request("GET", "/spot/pending-order", params=params, signed=True) or []

    def get_finished_orders(self, market: str, side: Optional[str] = None, page: int = 1,
                            limit: int = 100) -> List[Dict[str, Any]]:
        """Read-only. Note: orders cancelled with no fills are not stored by CoinEx and never appear."""
        params = {"market": market, "market_type": "SPOT", "side": side, "page": page, "limit": limit}
        return self._request("GET", "/spot/finished-order", params=params, signed=True) or []

    def get_order_status(self, market: str, order_id: int) -> Dict[str, Any]:
        return self._request("GET", "/spot/order-status", params={"market": market, "order_id": int(order_id)},
                             signed=True)

    def _require_trading(self) -> None:
        if live_trading_locked():
            raise TradingLockedError("Real order placement is locked in OnlyFunds 2 "
                                     "(core.trade_execution.LIVE_TRADING_LOCKED); allow_trading cannot override it.")
        if not self.allow_trading:
            raise TradingLockedError("Real order placement is locked in OnlyFunds 2.")

    def place_order(self, market: str, side: str, order_type: str, amount: float,
                    price: Optional[float] = None, client_id: Optional[str] = None,
                    ccy: Optional[str] = None) -> Dict[str, Any]:
        self._require_trading()
        if side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        if order_type not in ("limit", "market", "maker_only", "ioc", "fok"):
            raise ValueError(f"invalid order type {order_type}")
        if order_type != "market" and price is None:
            raise ValueError("price required for non-market orders")
        amount = _order_number(amount, market, "amount")     # before any request
        if price is not None:
            price = _order_number(price, market, "price")
        info = self.get_market(market)
        if not info.tradable:
            raise CoinExError(None, f"{market} is not available for API trading (status={info.status})")
        if ccy is not None and (not ccy or ccy not in (info.base_ccy, info.quote_ccy)):
            raise _order_refused(market, f"ccy {ccy!r} is neither the base ({info.base_ccy}) nor the quote "
                                         f"({info.quote_ccy}) currency")
        if price is not None:
            rounded = info.round_price(price)
            if rounded <= 0:
                raise _order_refused(market, f"price {price!r} rounds to zero at the market's "
                                             f"{info.quote_precision} decimal places")
            price = rounded
        if not (ccy and ccy == info.quote_ccy):  # amount in base currency
            amount = info.floor_amount(amount)
            if amount <= 0 or amount < info.min_amount:
                raise CoinExError(3127, f"amount {amount} below market minimum {info.min_amount}")
        body: Dict[str, Any] = {"market": market, "market_type": "SPOT", "side": side, "type": order_type,
                                "amount": format_decimal(amount)}
        if price is not None:
            body["price"] = format_decimal(price)
        if client_id:
            body["client_id"] = client_id
        if ccy:
            body["ccy"] = ccy
        try:
            return self._request("POST", "/spot/order", body=body, signed=True, retry=False)
        except CoinExNetworkError as exc:
            raise OrderStateUnknown(None, f"order {client_id} state unknown: {exc.message}")

    def cancel_order(self, market: str, order_id: int) -> Dict[str, Any]:
        self._require_trading()
        return self._request("POST", "/spot/cancel-order",
                             body={"market": market, "market_type": "SPOT", "order_id": int(order_id)},
                             signed=True, retry=False)


def _order_refused(market: Any, problem: str) -> ValueError:
    """Log a refused order and return the error for the caller to raise. Nothing has been sent."""
    message = f"core.coinex_client.CoinExClient.place_order: {market}: {problem}; order refused, not sent"
    logger.error(message)
    return ValueError(message)


def _order_number(value: Any, market: Any, field: str) -> float:
    """An order amount or price as a float: a real number (not text or a bool), finite and above zero."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise _order_refused(market, f"{field} is not a number ({describe_kind(value)})")
    try:
        number = float(value)
    except OverflowError:           # an integer too large for a float
        number = math.inf
    if not math.isfinite(number):
        raise _order_refused(market, f"{field} {number!r} is not finite")
    if number <= 0:
        raise _order_refused(market, f"{field} {number!r} is not above zero")
    return number


def _balance_refused(problem: str) -> CoinExError:
    """Log an unusable balance reply and return the error for the caller to raise."""
    message = f"core.coinex_client.CoinExClient.get_spot_balance: {problem}; balances refused"
    logger.error(message)
    return CoinExError(None, message)


def _validated_balances(data: Any) -> Dict[str, Dict[str, float]]:
    """Every balance row checked. Nothing is skipped, repaired or defaulted to zero."""
    if not isinstance(data, list):
        raise _balance_refused(f"expected a list, got {describe_kind(data)}")
    balances: Dict[str, Dict[str, float]] = {}
    for i, row in enumerate(data):
        if not isinstance(row, dict):
            raise _balance_refused(f"row {i}: expected an object, got {describe_kind(row)}")
        if "ccy" not in row:
            raise _balance_refused(f"row {i}: ccy is missing")
        ccy = row["ccy"]
        if not isinstance(ccy, str) or not ccy.strip():
            raise _balance_refused(f"row {i}: ccy is not a currency name ({describe_kind(ccy)})")
        where = f"row {i} ({ccy[:20]!r})"
        if ccy in balances:
            raise _balance_refused(f"{where}: ccy repeats an earlier row")
        amounts: Dict[str, float] = {}
        for field in ("available", "frozen"):
            if field not in row:
                raise _balance_refused(f"{where}: {field} is missing")
            try:
                number = _candle_number(row[field], where, field)
            except CandleDataError as exc:
                raise _balance_refused(str(exc)) from exc
            if number < 0:
                raise _balance_refused(f"{where}: {field} {number!r} is negative")
            amounts[field] = number
        balances[ccy] = amounts
    return balances


def format_decimal(x: float) -> str:
    """Shortest exact decimal string for a float (no binary-float artefacts, no exponent)."""
    s = format(Decimal(repr(float(x))), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


class CandleDataError(ValueError):
    """Raw candle data that cannot be used. The whole batch is refused; no row is repaired or dropped."""


CANDLE_FIELDS = ("created_at", "open", "high", "low", "close", "volume")
MAX_CANDLE_MS = pd.Timestamp.max.value // 10 ** 6      # last whole millisecond the UTC conversion can represent
_PLAIN_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def describe_kind(value: Any) -> str:
    """What an untrusted value is, without repeating its text."""
    if value is None:
        return "null"
    if isinstance(value, (str, list, tuple, dict)):
        return f"{type(value).__name__} of length {len(value)}"
    return type(value).__name__


def _candle_number(value: Any, where: str, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (str, numbers.Real)):
        raise CandleDataError(f"{where}: {field} is not a number ({describe_kind(value)})")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    except ValueError:
        number = None
    if number is not None and not math.isfinite(number):
        raise CandleDataError(f"{where}: {field} is not finite ({describe_kind(value)})")
    if number is None or isinstance(value, str) and not _PLAIN_DECIMAL.fullmatch(value):
        raise CandleDataError(f"{where}: {field} is not a plain decimal number ({describe_kind(value)})")
    return number


def _candle_time(value: Any, where: str) -> int:
    """An exact whole millisecond from 0 to MAX_CANDLE_MS. Seconds are never guessed to be milliseconds."""
    number = _candle_number(value, where, "created_at")
    try:
        exact = int(value) if isinstance(value, numbers.Integral) else Decimal(value if isinstance(value, str) else number)
    except InvalidOperation:
        raise CandleDataError(f"{where}: created_at is not a usable number ({describe_kind(value)})") from None
    if not 0 <= exact <= MAX_CANDLE_MS:
        raise CandleDataError(f"{where}: created_at {number!r} is outside 0 to {MAX_CANDLE_MS} milliseconds")
    if exact != int(exact):
        raise CandleDataError(f"{where}: created_at is not a whole number of milliseconds ({describe_kind(value)})")
    return int(exact)


def _validated_candles(data: Any, context: str) -> List[Dict[str, Any]]:
    """Every row checked, in the order received, with ``created_at`` as an exact int and the other fields as received."""
    if not isinstance(data, list):
        raise CandleDataError(f"{context}: candles expected a list, got {describe_kind(data)}")
    rows: List[Dict[str, Any]] = []
    first_row: Dict[int, int] = {}
    for i, row in enumerate(data):
        where = f"{context} row {i}"
        if not isinstance(row, dict):
            raise CandleDataError(f"{where}: expected an object, got {describe_kind(row)}")
        for field in CANDLE_FIELDS:
            if field not in row:
                raise CandleDataError(f"{where}: {field} is missing")
        stamp = _candle_time(row["created_at"], where)
        where = f"{where} (timestamp {stamp})"
        fields = CANDLE_FIELDS + (("value",) if "value" in row else ())
        number = {f: _candle_number(row[f], where, f) for f in fields[1:]}
        for field in ("open", "high", "low", "close"):
            if number[field] <= 0:
                raise CandleDataError(f"{where}: {field} {number[field]!r} is not above zero")
        for field in fields[5:]:
            if number[field] < 0:
                raise CandleDataError(f"{where}: {field} {number[field]!r} is negative")
        if number["high"] < max(number["open"], number["low"], number["close"]):
            raise CandleDataError(f"{where}: high {number['high']!r} is below open, low or close")
        if number["low"] > min(number["open"], number["close"]):
            raise CandleDataError(f"{where}: low {number['low']!r} is above open or close")
        if rows and ("value" in row) != ("value" in rows[0]):
            raise CandleDataError(f"{where}: value is {'present' if 'value' in row else 'missing'}, unlike row 0")
        if stamp in first_row:
            raise CandleDataError(f"{where}: created_at repeats row {first_row[stamp]}")
        first_row[stamp] = i
        rows.append(dict({f: row[f] for f in fields}, created_at=stamp))
    return rows


def klines_to_frame(data: List[Dict[str, Any]], *, context: str = "core.coinex_client.klines_to_frame") -> pd.DataFrame:
    """Candles sorted by time. Any malformed or repeated row raises CandleDataError; an empty list gives an empty frame."""
    cols = ["timestamp", "created_at", "Open", "High", "Low", "Close", "Volume", "Value"]
    rows = _validated_candles(data, context)
    if not rows:
        logger.warning("%s: empty candle list", context)
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close",
                            "volume": "Volume", "value": "Value"})
    for c in ("Open", "High", "Low", "Close", "Volume", "Value"):
        if c in df.columns:
            try:
                df[c] = pd.to_numeric(df[c])
            except (ValueError, TypeError, OverflowError) as exc:
                raise CandleDataError(f"{context}: {c.lower()} column cannot be stored ({type(exc).__name__})") from None
    df["created_at"] = df["created_at"].astype("int64")
    df["timestamp"] = pd.to_datetime(df["created_at"], unit="ms", utc=True)
    # pandas rounds some strings differently from float(), so the stored numbers are checked as well as the received ones.
    for i, (o, h, low, c, v) in enumerate(zip(*(df[k].tolist() for k in ("Open", "High", "Low", "Close", "Volume")))):
        extra = df["Value"].iloc[i] if "Value" in df.columns else 0
        if not (0 < low <= min(o, c) and max(o, c) <= h < math.inf and 0 <= v < math.inf and 0 <= extra < math.inf):
            raise CandleDataError(f"{context} row {i} (timestamp {rows[i]['created_at']}): open, high, low, close, volume or value "
                                  "is not valid after conversion for storage")
    df = df.sort_values("created_at").reset_index(drop=True)
    return df[[c for c in cols if c in df.columns]]


def candle_interval_ms(interval: Any, context: str) -> int:
    """Length of one candle in milliseconds. An unknown interval is refused, never assumed to be 5m."""
    if not isinstance(interval, str) or interval not in INTERVAL_SECONDS:
        shown = repr(interval[:20]) if isinstance(interval, str) else describe_kind(interval)
        raise ValueError(f"{context}: unsupported interval {shown}; use one of {list(INTERVAL_SECONDS)}")
    return INTERVAL_SECONDS[interval] * 1000


def candle_clock(now_ms: Any, context: str) -> int:
    """The one clock reading, in whole milliseconds, used for a whole request. ``None`` reads the system clock once."""
    if now_ms is None:
        try:
            now_ms = int(time.time() * 1000)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{context}: the system clock is unusable ({type(exc).__name__})") from exc
    if isinstance(now_ms, bool) or not isinstance(now_ms, numbers.Integral):
        raise ValueError(f"{context}: now_ms is not a whole number of milliseconds ({describe_kind(now_ms)})")
    if not 0 < now_ms <= MAX_CANDLE_MS:
        raise ValueError(f"{context}: now_ms {int(now_ms)} is outside 1 to {MAX_CANDLE_MS} milliseconds")
    return int(now_ms)


def refuse_future_candles(frame: pd.DataFrame, now_ms: int, context: str) -> None:
    """Refuse a validated frame holding a candle that opens after the clock. A bar that is still forming is allowed here."""
    for i, stamp in enumerate(frame["created_at"].tolist()):
        if stamp > now_ms:
            raise CandleDataError(f"{context} row {i} in time order (timestamp {stamp}): opens {stamp - now_ms} ms after the "
                                  f"clock {now_ms}; a future candle is never hidden or dropped")


def top_usdt_markets(client: CoinExClient, limit: int = 200, min_quote_volume: float = 0.0,
                     exclude: Optional[set] = None) -> List[str]:
    """Tradable USDT spot markets ranked by 24h quote volume (``value``)."""
    exclude = exclude or set()
    markets = client.get_markets()
    tickers = client.get_tickers()
    ranked = []
    leveraged = ("3L", "3S", "5L", "5S", "UP", "DOWN", "BULL", "BEAR")
    for t in tickers:
        m = t.get("market", "")
        info = markets.get(m)
        if not info or info.quote_ccy != "USDT" or not info.tradable or m in exclude:
            continue
        if any(info.base_ccy.endswith(x) for x in leveraged):
            continue
        try:
            value = float(t.get("value", 0) or 0)
        except (TypeError, ValueError):
            continue
        if value >= min_quote_volume:
            ranked.append((m, value))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return [m for m, _ in ranked[:limit]]
