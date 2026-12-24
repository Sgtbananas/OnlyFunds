"""Fetch candles from CoinEx into the local cache (data/cache/) for offline backtests.

CoinEx is retired from active venue options (core.venues): fetching is refused with the reason. Reading candles
already in the cache (load_historical_data) still works.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pandas as pd  # noqa: E402

from core import venues  # noqa: E402
from core.core_data import fetch_klines, load_cached  # noqa: E402


def save_historical_data(pair: str, interval: str = "5m", limit: int = 1000) -> pd.DataFrame:
    """Fetch and cache candles; each run appends new bars to the cached history."""
    venues.require_active(venues.CORE_DATA_VENUE, "historical candle download")
    df = fetch_klines(pair, interval, limit)
    print(f"{pair} {interval}: {len(df)} bars ({df.attrs.get('source', '?')})")
    return df


def load_historical_data(pair: str, interval: str = "5m") -> pd.DataFrame:
    return load_cached(pair, interval)


if __name__ == "__main__":
    try:
        save_historical_data("BTCUSDT", "5m", 1000)
    except venues.VenueUnavailable as exc:
        print(venues.refusal_line(exc))
        sys.exit(venues.EXIT_VENUE_UNAVAILABLE)
