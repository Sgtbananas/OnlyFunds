"""Binance public market data for paper trading. Read-only: no keys, no signing, no account or order endpoints.

Only GET requests to the allowlisted public paths below are possible. Redirects are refused and environment proxies are
ignored. Candles, last prices and quotes all come from Binance spot, so they are never mixed with another venue's prices.
"""
from __future__ import annotations

import logging
import math
import time
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import requests

from core.coinex_client import INTERVAL_SECONDS, MarketInfo, klines_to_frame

BASE_URL = "https://api.binance.com/api/v3"
TIMEOUT_S = 10
MAX_KLINES = 1000
INTERVALS = ("5m", "15m", "30m", "1h", "4h", "1d")
ASSUMED_FEE_RATE = 0.002       # conservative placeholder; paper settings supply the fee actually charged
DEFAULT_MIN_NOTIONAL = 5.0
ALLOWED_PATHS = frozenset({"/exchangeInfo", "/klines", "/depth", "/ticker/24hr", "/ticker/price"})

logger = logging.getLogger(__name__)


class BinanceMarketError(RuntimeError):
    """A public read failed or returned something unusable."""


def _decimals(step: Any) -> int:
    value = Decimal(str(step))
    if value <= 0:
        raise ValueError("step must be positive")
    return max(0, -value.normalize().as_tuple().exponent)


def _market_row(row: Dict[str, Any]):
    filters = {f.get("filterType"): f for f in row.get("filters", [])}
    lot, price = filters["LOT_SIZE"], filters["PRICE_FILTER"]
    notional = filters.get("NOTIONAL") or filters.get("MIN_NOTIONAL") or {}
    is_open = row.get("status") == "TRADING" and bool(row.get("isSpotTradingAllowed", True))
    info = MarketInfo(market=str(row["symbol"]), base_ccy=str(row["baseAsset"]), quote_ccy=str(row["quoteAsset"]),
                      base_precision=_decimals(lot["stepSize"]), quote_precision=_decimals(price["tickSize"]),
                      min_amount=float(lot["minQty"]), maker_fee_rate=ASSUMED_FEE_RATE, taker_fee_rate=ASSUMED_FEE_RATE,
                      status="online" if is_open else "paused", api_trading=is_open)
    return info, float(notional.get("minNotional") or DEFAULT_MIN_NOTIONAL)


class BinanceMarketClient:
    has_credentials = False
    venue = "binance"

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
            markets, minimums, skipped = {}, {}, 0
            for row in rows:
                try:
                    info, minimum = _market_row(row)
                except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError):
                    skipped += 1
                    continue
                markets[info.market], minimums[info.market] = info, minimum
            if skipped:
                logger.warning("Binance market list: skipped %s unusable row(s)", skipped)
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
        rows = self._get("/ticker/24hr")
        if not isinstance(rows, list):
            raise BinanceMarketError("Binance ticker list has an unexpected shape")
        wanted = set(markets) if markets else None
        out = [{"market": r["symbol"], "last": r["lastPrice"], "value": r.get("quoteVolume", "0"), "bid": r.get("bidPrice"),
                "ask": r.get("askPrice")} for r in rows if isinstance(r, dict) and r.get("symbol") and r.get("lastPrice")]
        return [t for t in out if t["market"] in wanted] if wanted else out

    def get_ticker(self, market: str) -> Dict[str, Any]:
        row = self._get("/ticker/price", {"symbol": market})
        try:
            last = row["price"]
            if not math.isfinite(float(last)) or float(last) <= 0:
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise BinanceMarketError(f"Binance sent no usable price for {market}") from exc
        return {"market": market, "last": last}

    def get_quote(self, market: str) -> SimpleNamespace:
        """Best bid, best ask and the size quoted at the ask. A missing or crossed book is refused."""
        book = self._get("/depth", {"symbol": market, "limit": 5})
        try:
            bid = float(book["bids"][0][0])
            ask, ask_qty = float(book["asks"][0][0]), float(book["asks"][0][1])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise BinanceMarketError(f"Binance has no two-sided quote for {market}") from exc
        if not all(math.isfinite(x) for x in (bid, ask, ask_qty)) or not 0 < bid < ask or ask_qty <= 0:
            raise BinanceMarketError(f"Binance quote for {market} is invalid")
        return SimpleNamespace(bid=bid, ask=ask, max_buy_qty=ask_qty)

    def get_klines(self, market: str, interval: str = "5m", limit: int = 500, drop_unclosed: bool = True,
                   now_ms: Optional[int] = None) -> pd.DataFrame:
        if interval not in INTERVALS:
            raise ValueError(f"unsupported Binance interval {interval}; use one of {list(INTERVALS)}")
        limit = int(max(1, min(MAX_KLINES, limit)))
        now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        rows = self._get("/klines", {"symbol": market, "interval": interval, "limit": min(MAX_KLINES, limit + 1)})
        if not isinstance(rows, list):
            raise BinanceMarketError(f"Binance candles for {market} have an unexpected shape")
        try:
            frame = klines_to_frame([{"created_at": int(r[0]), "open": r[1], "high": r[2], "low": r[3], "close": r[4],
                                      "volume": r[5], "value": r[7]} for r in rows])
        except (IndexError, TypeError, ValueError) as exc:
            raise BinanceMarketError(f"Binance candles for {market} are malformed") from exc
        if drop_unclosed and not frame.empty:
            frame = frame[frame["created_at"] + INTERVAL_SECONDS[interval] * 1000 <= now_ms].reset_index(drop=True)
        return frame.tail(limit).reset_index(drop=True)
