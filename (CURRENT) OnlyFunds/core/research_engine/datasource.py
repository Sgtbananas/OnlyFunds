"""Market-data sources for the research engine (RL1: synthetic only).

A source has the shape later public adapters will follow: a ``fingerprint`` that identifies exactly what it
produces, and ``bars(start_index, count)``, which returns completed candles as plain rows
(``created_at`` in ms UTC, ``open``, ``high``, ``low``, ``close``, ``volume``).

``SyntheticSource`` is deterministic:
- bar ``i`` depends only on (seed, world, parameters, i), never on how the range is split into calls, so
  re-generating any segment reproduces it byte for byte;
- symbols must start with ``SYN`` and timestamps start in the year 2000, so synthetic bars cannot be mistaken for
  real market data;
- every synthetic dataset is **ineligible** for confirmatory evidence and for any profitability claim (enforced by
  ``datasets``).

Two worlds are available for later pipeline tests:
- ``noise``: a random walk with no edge;
- ``planted``: the same walk plus a known causal momentum term (each return gets ``+beta * sign(previous return)``).
  It exists so later stages can be checked to find a known signal. It says nothing about real markets.

No public adapter, network access, credentials or exchange client exists in RL1 (D-14 / D-21 decide a public
source).
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List

import numpy as np

from core.research_engine.jobs import canonical, sha256_bytes

GENERATOR = "of2.synthetic_ohlcv"
GENERATOR_VERSION = 1
INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000, "1h": 3_600_000,
               "4h": 14_400_000, "1d": 86_400_000}
WORLDS = {"noise": 1, "planted": 2}
SYNTHETIC_EPOCH_MS = 946_684_800_000  # 2000-01-01T00:00:00Z
SYMBOL_RE = re.compile(r"^SYN[A-Z0-9]{1,20}$")
MAX_BARS = 2_000_000
PRICE_DECIMALS = 8


class SourceError(ValueError):
    pass


class SyntheticSource:
    kind = "synthetic"

    def __init__(self, symbol: str, interval: str = "1h", seed: int = 0, world: str = "noise",
                 start_ms: int = SYNTHETIC_EPOCH_MS, start_price: float = 100.0, sigma: float = 0.01,
                 beta: float = 0.002, spread: float = 0.004):
        if not isinstance(symbol, str) or not SYMBOL_RE.match(symbol):
            raise SourceError("synthetic symbols must match SYN[A-Z0-9]{1,20} (so they cannot pass as real markets)")
        if interval not in INTERVAL_MS:
            raise SourceError(f"unsupported interval {interval!r}")
        if world not in WORLDS:
            raise SourceError(f"unknown world {world!r}; use one of {sorted(WORLDS)}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise SourceError("seed must be a non-negative integer")
        if isinstance(start_ms, bool) or not isinstance(start_ms, int) or start_ms % INTERVAL_MS[interval]:
            raise SourceError("start_ms must be an integer on the interval grid")
        for name, v in (("start_price", start_price), ("sigma", sigma), ("beta", beta), ("spread", spread)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise SourceError(f"{name} must be a finite non-negative number")
        if start_price <= 0 or sigma <= 0:
            raise SourceError("start_price and sigma must be positive")
        self.symbol, self.interval, self.seed, self.world = symbol, interval, seed, world
        self.start_ms, self.step_ms = start_ms, INTERVAL_MS[interval]
        self.params = {"start_price": float(start_price), "sigma": float(sigma),
                       "beta": float(beta) if world == "planted" else 0.0, "spread": float(spread)}

    # ------------------------------------------------------------------ identity
    def descriptor(self) -> Dict[str, Any]:
        return {"kind": self.kind, "generator": GENERATOR, "generator_version": GENERATOR_VERSION,
                "symbol": self.symbol, "interval": self.interval, "seed": self.seed, "world": self.world,
                "start_ms": self.start_ms, "params": self.params}

    @property
    def fingerprint(self) -> str:
        return sha256_bytes(canonical(self.descriptor()).encode())

    def open_ms(self, index: int) -> int:
        return self.start_ms + index * self.step_ms

    # ------------------------------------------------------------------ bars
    def bars(self, start_index: int, count: int) -> List[Dict[str, Any]]:
        """Bars ``start_index .. start_index + count - 1``. The whole path up to the end is drawn from one seeded
        stream, so the result does not depend on how ranges are split."""
        for name, v in (("start_index", start_index), ("count", count)):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise SourceError(f"{name} must be a non-negative integer")
        if count == 0:
            return []
        end = start_index + count
        if end > MAX_BARS:
            raise SourceError(f"at most {MAX_BARS} synthetic bars")
        # separate child streams, so each array is a prefix of the same infinite sequence whatever ``end`` is
        # the symbol is part of the seed, so two synthetic symbols never share a price path
        symbol_code = int(sha256_bytes(self.symbol.encode())[:8], 16)
        z_ss, u_ss = np.random.SeedSequence([self.seed, WORLDS[self.world], symbol_code]).spawn(2)
        z = np.random.Generator(np.random.PCG64(z_ss)).standard_normal(end)
        u = np.random.Generator(np.random.PCG64(u_ss)).random((end, 3))
        p = self.params
        rets = p["sigma"] * z
        if self.world == "planted" and p["beta"]:
            out = np.empty(end)
            prev = 0.0
            for i in range(end):  # causal: uses only the previous realised return
                out[i] = rets[i] + p["beta"] * (1.0 if prev > 0 else -1.0 if prev < 0 else 0.0)
                prev = out[i]
            rets = out
        close = p["start_price"] * np.exp(np.cumsum(rets))
        open_ = np.concatenate([[p["start_price"]], close[:-1]])
        hi = np.maximum(open_, close) * (1.0 + u[:, 0] * p["spread"])
        lo = np.minimum(open_, close) * (1.0 - u[:, 1] * p["spread"])
        vol = 1000.0 * (0.5 + u[:, 2])
        rows = []
        for i in range(start_index, end):
            o, c = round(float(open_[i]), PRICE_DECIMALS), round(float(close[i]), PRICE_DECIMALS)
            h = max(round(float(hi[i]), PRICE_DECIMALS), o, c)
            lw = min(round(float(lo[i]), PRICE_DECIMALS), o, c)
            rows.append({"created_at": self.open_ms(i), "open": o, "high": h, "low": lw, "close": c,
                         "volume": round(float(vol[i]), PRICE_DECIMALS)})
        return rows
