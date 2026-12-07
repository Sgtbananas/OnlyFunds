"""Market data access: the selected venue's public data (read-only) with a separate local CSV cache for each venue.

``fetch_klines`` pulls completed candles from an active venue. When the network is
unavailable it falls back to the most recent cached copy, and says so via
``df.attrs["source"]`` so the UI can show where data came from.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, List, Optional

import pandas as pd

from core import venues
from core.coinex_client import INTERVAL_MAP  # shared interval table; the CoinEx client is never created
from core.indicators import add_indicators, validate_ohlcv  # re-exported

logger = logging.getLogger(__name__)

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CACHE_DIR = os.path.join(APP_ROOT, "data", "cache")
DEFAULT_PAIRS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "LTCUSDT", "BNBUSDT"]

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


def save_data(df: pd.DataFrame, pair: str, interval: str = "5m", *, venue: Optional[str] = None) -> None:
    selected = venues.PAPER_DATA_VENUE if venue is None else venue
    os.makedirs(cache_dir(selected), exist_ok=True)
    path = _cache_path(pair, interval, selected)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_cached(pair: str, interval: str = "5m", limit: Optional[int] = None, *,
                venue: Optional[str] = None) -> pd.DataFrame:
    selected = venues.PAPER_DATA_VENUE if venue is None else venue
    path = _cache_path(pair, interval, selected)
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    if limit:
        df = df.tail(int(limit)).reset_index(drop=True)
    df.attrs["source"], df.attrs["venue"] = "cache", selected
    return df


def fetch_klines(pair: str, interval: str = "5m", limit: int = 1000, use_cache_fallback: bool = True,
                 client: Optional[Any] = None, *, venue: Optional[str] = None) -> pd.DataFrame:
    """Completed candles with a source and cache fixed for the entire request."""
    selected = venues.PAPER_DATA_VENUE if venue is None else venue
    if interval not in INTERVAL_MAP:
        raise ValueError(f"Unsupported interval {interval}")
    if client is None and _client is None and selected not in venues.PAPER_VENUES:
        # no active venue: saved candles only, never a network call
        cached = load_cached(pair, interval, limit, venue=selected) if use_cache_fallback else pd.DataFrame()
        if cached.empty:
            get_client(selected)   # raises VenueUnavailable with the reason
        return cached
    client = client if client is not None else get_client(selected)
    if getattr(client, "venue", selected) != selected:
        raise venues.VenueMismatch(selected, "MISMATCH", "Candle client belongs to a different venue")
    try:
        df = client.get_klines(pair, interval=interval, limit=limit)
        if df.attrs.get("venue", selected) != selected:
            raise venues.VenueMismatch(selected, "MISMATCH", "Candle response belongs to a different venue")
        if df.empty:
            raise RuntimeError(f"no candles returned for {pair}")
        merged = _merge_with_cache(df, pair, interval, venue=selected)
        save_data(merged, pair, interval, venue=selected)
        out = merged.tail(int(limit)).reset_index(drop=True)
        out.attrs["source"], out.attrs["venue"] = "exchange", selected
        return out
    except venues.VenueMismatch:
        raise
    except Exception as exc:
        if not use_cache_fallback:
            raise
        logger.warning("Live kline fetch failed for %s %s (%s); using cache", pair, interval, exc)
        cached = load_cached(pair, interval, limit, venue=selected)
        if cached.empty:
            raise
        return cached


def _merge_with_cache(df: pd.DataFrame, pair: str, interval: str, *, venue: Optional[str] = None) -> pd.DataFrame:
    """Append candles only to the cache of the request's captured venue."""
    cached = load_cached(pair, interval, venue=venue)
    if cached.empty or "created_at" not in cached.columns:
        return df
    merged = pd.concat([cached, df], ignore_index=True)
    merged = merged.drop_duplicates("created_at", keep="last").sort_values("created_at")
    return merged.reset_index(drop=True)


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
           "TRADING_PAIRS", "get_client", "DEFAULT_PAIRS"]
