"""Candle data quality checks (missing candles, duplicates)."""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

from core.coinex_client import INTERVAL_SECONDS

logger = logging.getLogger(__name__)


def _open_times_ms(df: pd.DataFrame) -> Optional[np.ndarray]:
    """Candle open times in epoch ms, or None when the frame has no time column. Null or unparseable times raise."""
    where = "core.data_quality._open_times_ms"
    if "created_at" in df.columns:
        raw = pd.to_numeric(df["created_at"], errors="coerce")
        bad = np.flatnonzero(~np.isfinite(raw.to_numpy("float64")))
        if len(bad):
            logger.error("%s: created_at has %s null or non-numeric value(s) at row(s) %s", where, len(bad), bad[:10].tolist())
            raise ValueError(f"{where}: created_at has {len(bad)} null or non-numeric value(s) at row(s) {bad[:10].tolist()}")
        return raw.to_numpy("int64")
    if "timestamp" in df.columns:
        col = df["timestamp"]
        mixed = {"format": "mixed"} if col.dtype == object else {}
        times = pd.to_datetime(col, utc=True, errors="coerce", **mixed)
        bad = np.flatnonzero(times.isna().to_numpy())
        if len(bad):
            logger.error("%s: timestamp has %s null or unparseable value(s) at row(s) %s", where, len(bad), bad[:10].tolist())
            raise ValueError(f"{where}: timestamp has {len(bad)} null or unparseable value(s) at row(s) {bad[:10].tolist()}")
        return times.dt.as_unit("ms").astype("int64").to_numpy()
    return None


def missing_candles(df: pd.DataFrame, interval: str, last_n: Optional[int] = None) -> int:
    """Number of candles absent between the first and last bar (optionally only the last ``last_n`` bars, by time).
    An unknown interval or a frame with rows but no time column raises: it is never reported as zero missing."""
    where = "core.data_quality.missing_candles"
    if interval not in INTERVAL_SECONDS:
        logger.error("%s: unknown interval %r (columns %s)", where, interval, list(df.columns))
        raise ValueError(f"{where}: unknown interval {interval!r}; known: {sorted(INTERVAL_SECONDS)}")
    t = _open_times_ms(df)
    if t is None:
        if len(df) == 0:
            return 0
        logger.error("%s: interval %s: no created_at or timestamp column (columns %s)", where, interval, list(df.columns))
        raise ValueError(f"{where}: interval {interval}: no created_at or timestamp column in {list(df.columns)}")
    t = np.sort(t)
    if len(t) < 2:
        return 0
    if last_n:
        t = t[-last_n:]
    step = INTERVAL_SECONDS[interval] * 1000
    gaps = np.diff(t) // step - 1
    return int(gaps[gaps > 0].sum())


def has_duplicates(df: pd.DataFrame) -> bool:
    t = _open_times_ms(df)
    return t is not None and len(np.unique(t)) != len(t)
