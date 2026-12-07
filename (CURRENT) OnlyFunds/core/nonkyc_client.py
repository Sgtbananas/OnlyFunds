"""NonKYC public market data for paper trading. Read-only: no keys, no signing, no account or order endpoints.

Only GET requests to the allowlisted public paths below are possible. Redirects are refused and environment proxies are
ignored. Pairs use the app's form (``BTCUSDT``) and are mapped to NonKYC's (``BTC_USDT``) from its own market list.
"""
from __future__ import annotations

import logging
import math
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from core.coinex_client import INTERVAL_SECONDS, MarketInfo, klines_to_frame

BASE_URL = "https://api.nonkyc.io/api/v2"
TIMEOUT_S = 10
MAX_KLINES = 1000
RESOLUTION_MINUTES = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "12h": 720, "1d": 1440}
ASSUMED_FEE_RATE = 0.002       # conservative placeholder; paper settings supply the fee actually charged
# Stablecoins, pegged assets and wrapped copies: not useful as trend-trading markets.
PEGGED_BASES = {"USDT", "USDC", "DAI", "FDUSD", "TUSD", "USDP", "BUSD", "USDD", "USDE", "USDS", "USD1", "PYUSD", "FRAX",
                "GUSD", "LUSD", "EURC", "EURT", "PAXG", "XAUT", "WBTC", "WETH", "STETH", "BTCB", "BTCB2"}

logger = logging.getLogger(__name__)


class NonKYCError(RuntimeError):
    """A public read failed or returned something unusable."""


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
    def _ticker(row: Dict[str, Any]) -> Dict[str, Any]:
        return {"market": str(row["ticker_id"]).replace("_", ""), "last": row["last_price"],
                "value": row.get("target_volume", "0"), "bid": row.get("bid"), "ask": row.get("ask")}

    def get_tickers(self, markets: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        rows = self._get("/tickers")
        if not isinstance(rows, list):
            raise NonKYCError("NonKYC ticker list has an unexpected shape")
        out = [self._ticker(r) for r in rows if isinstance(r, dict) and r.get("ticker_id") and r.get("last_price")]
        return [t for t in out if t["market"] in set(markets)] if markets else out

    def get_ticker(self, market: str) -> Dict[str, Any]:
        row = self._get(f"/ticker/{self._symbol(market)}")
        try:
            ticker = self._ticker(row)
            if float(ticker["last"]) <= 0:
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise NonKYCError(f"NonKYC sent no usable price for {market}") from exc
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
        limit = int(max(1, min(MAX_KLINES, limit)))
        now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        step_s = INTERVAL_SECONDS[interval]
        doc = self._get("/market/candles", {"symbol": self._symbol(market), "resolution": RESOLUTION_MINUTES[interval],
                                            "from": now_ms // 1000 - (limit + 2) * step_s, "to": now_ms // 1000,
                                            "countBack": limit + 1})
        bars = doc.get("bars") if isinstance(doc, dict) else None
        if not isinstance(bars, list):
            raise NonKYCError(f"NonKYC candles for {market} have an unexpected shape")
        frame = klines_to_frame([{"created_at": b["time"], "open": b["open"], "high": b["high"], "low": b["low"],
                                  "close": b["close"], "volume": b["volume"]} for b in bars])
        if drop_unclosed and not frame.empty:
            frame = frame[frame["created_at"] + step_s * 1000 <= now_ms].reset_index(drop=True)
        return frame.tail(limit).reset_index(drop=True)
