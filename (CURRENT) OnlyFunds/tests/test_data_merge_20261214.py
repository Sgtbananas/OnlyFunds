"""Merge of DATA02 (saved-candle boundary) with RESUME (history recovery), 14 Dec 2026.

Covers what neither pack's own tests cover once the two are combined:
- a saved file with a bad candle (left by an older version or edited outside the app) refuses the whole fetch before
  any history range read, and is left byte-identical (RESUME's "kept, recovery skipped" case, under DATA02's rule);
- recovery and the save both use the one request clock;
- the decimal patterns no longer take quadratic time on long non-numbers, and accept and refuse the same text;
- each save leaves the saved file and its lock file, never a temporary or partial file.
No network: requests.Session.request raises if reached.
"""
import os
import time

import pandas as pd
import pytest
import requests

import core.binance_market_client as B
import core.coinex_client as C
import core.nonkyc_client as N
from core import core_data as D
from core import venues

HOUR = 3_600_000
T0 = 1_795_240_800_000
PAIR = "BTCUSDT"
HEAD = "timestamp,created_at,Open,High,Low,Close,Volume,Value"


@pytest.fixture(autouse=True)
def private(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(requests.Session, "request", boom)
    monkeypatch.setenv("OF2_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("OF2_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(venues, "PAPER_DATA_VENUE", "binance")
    monkeypatch.setattr(venues, "ACTIVE_VENUES", ("binance",))
    monkeypatch.setattr(D, "_client", None)
    monkeypatch.setattr(D, "_client_venue", None)
    monkeypatch.setattr(D, "_recovery_state", {})      # recovery memory is per process; each test starts clean
    return tmp_path


def candle(i):
    return {"created_at": T0 + i * HOUR, "open": 10.0, "high": 12.0, "low": 9.0, "close": 11.0, "volume": 5.0,
            "value": 55.0}


def line(i, high="12"):
    ts = str(pd.Timestamp(T0 + i * HOUR, unit="ms", tz="UTC"))
    return f"{ts},{T0 + i * HOUR},10,{high},9,11,5,55"


def put(lines):
    path = D._cache_path(PAIR, "1h", "binance")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(("\n".join([HEAD] + lines) + "\n").encode("utf-8"))
    return path


def content(path):
    with open(path, "rb") as f:
        return f.read()


def files(root):
    return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs)


class RangeFeed:
    """A Binance-like client offering both reads; records every clock it is given."""
    venue = "binance"
    range_max_bars = 100

    def __init__(self, fresh, history=()):
        self.fresh, self.history = list(fresh), {c["created_at"]: c for c in history}
        self.kline_clocks, self.range_calls = [], []

    def get_klines(self, pair, interval="1h", limit=500, now_ms=None, **kw):
        self.kline_clocks.append(now_ms)
        return C.klines_to_frame([candle(i) for i in self.fresh])

    def get_klines_range(self, pair, interval, start_ms, end_ms, now_ms=None):
        self.range_calls.append((start_ms, end_ms, now_ms))
        rows = [c for t, c in sorted(self.history.items()) if start_ms <= t <= end_ms]
        frame = C.klines_to_frame(rows)
        frame.attrs.update(venue=self.venue, market=pair, interval=interval, range_start_ms=start_ms,
                           range_end_ms=end_ms)                     # as the real range readers label their answer
        return frame


def test_bad_saved_candle_refuses_the_fetch_before_any_range_read(private):
    path = put([line(i) for i in range(0, 5)] + [line(5, high="1")] + [line(i) for i in range(7, 9)])   # hole at 6
    before = content(path)
    feed = RangeFeed(fresh=[9], history=[candle(6)])
    with pytest.raises(D.CandleCacheError) as e:
        D.fetch_klines(PAIR, "1h", 5, client=feed, now_ms=T0 + 10 * HOUR)
    text = str(e.value)
    assert "core.core_data." in text and PAIR in text and path in text and "high" in text, text
    assert feed.range_calls == []                          # no recovery around a bad saved file
    assert content(path) == before and files(private / "cache") == [os.path.relpath(path, private / "cache")]


def test_recovery_and_save_use_the_one_request_clock(private):
    put([line(i) for i in range(0, 6)] + [line(i) for i in range(7, 9)])          # hole at 6
    now = T0 + 10 * HOUR
    feed = RangeFeed(fresh=[8, 9], history=[candle(6)])
    out = D.fetch_klines(PAIR, "1h", 10, client=feed, now_ms=now)
    assert feed.kline_clocks == [now] and [c[2] for c in feed.range_calls] == [now]
    assert out.attrs["history"]["recovery"]["status"] == "complete", out.attrs["history"]
    saved = D.load_cached(PAIR, "1h", venue="binance", now_ms=now)
    assert saved["created_at"].tolist() == [T0 + i * HOUR for i in range(10)]


def test_save_leaves_only_the_saved_file_and_its_lock(private):
    feed = RangeFeed(fresh=[0, 1, 2])
    D.fetch_klines(PAIR, "1h", 3, client=feed, now_ms=T0 + 3 * HOUR)
    name = os.path.join("binance", PAIR + "_1h.csv")
    assert files(private / "cache") == [name, name + ".lock"]


PATTERNS = {"binance": lambda: B._DECIMAL, "nonkyc": lambda: N._DECIMAL, "coinex": lambda: C._PLAIN_DECIMAL}


@pytest.mark.parametrize("venue", sorted(PATTERNS))
def test_decimal_pattern_accepts_and_refuses_the_same_text(venue):
    pattern = PATTERNS[venue]()
    for ok in ("1", "1.", "1.5", ".5", "-0.25", "+3", "1e5", "1.5E-3", "0012.3400"):
        assert pattern.fullmatch(ok), (venue, ok)
    for bad in ("", ".", "-", "1.2.3", "e5", "1e", "1e+", "1,5", " 1", "1 ", "nan", "inf", "0x10", "1_000"):
        assert not pattern.fullmatch(bad), (venue, bad)


@pytest.mark.parametrize("venue", sorted(PATTERNS))
def test_decimal_pattern_is_fast_on_a_long_non_number(venue):
    pattern = PATTERNS[venue]()
    text = "1" * 20000 + "x"
    t0 = time.perf_counter()
    assert not pattern.fullmatch(text)
    assert time.perf_counter() - t0 < 0.5, venue       # the old pattern took quadratic time here


class NoCalls:
    """A session that fails the test if any request is sent."""
    trust_env = True

    def request(self, *a, **k):
        raise AssertionError("a request was sent before the clock was checked")


@pytest.mark.parametrize("make", [lambda: B.BinanceMarketClient(NoCalls()), lambda: N.NonKYCPublicClient(NoCalls())],
                         ids=["binance", "nonkyc"])
@pytest.mark.parametrize("bad", [True, 1.5, -1, 0, 10 ** 20, "1795240800000"], ids=repr)
def test_range_read_refuses_a_bad_clock_before_any_request(make, bad):
    client = make()
    with pytest.raises(ValueError, match="get_klines_range: BTCUSDT 1h: now_ms"):
        client.get_klines_range("BTCUSDT", "1h", T0, T0 + 2 * HOUR, now_ms=bad)


def test_write_lock_held_by_another_process_blocks_then_frees(private, monkeypatch):
    """The cross-process half of RESUME's write lock: while another process holds a saved file's lock, this process
    waits and then refuses (TimeoutError naming the other process); once that process ends, the lock is free."""
    import subprocess
    import sys
    path = D._cache_path(PAIR, "1h", "binance")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    app = os.path.dirname(os.path.dirname(os.path.abspath(D.__file__)))
    child = ("import sys, time; sys.path.insert(0, sys.argv[1]); from core import core_data as D\n"
             "with D._cache_write_lock(sys.argv[2], 'child'):\n    print('held', flush=True); time.sleep(8)\n")
    proc = subprocess.Popen([sys.executable, "-B", "-c", child, app, path], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    try:
        assert proc.stdout.readline().strip() == "held", proc.stderr.read()
        monkeypatch.setattr(D, "CACHE_LOCK_TIMEOUT_S", 0.5)
        with pytest.raises(TimeoutError, match="another process held the write lock"):
            with D._cache_write_lock(path, "test"):
                pass
    finally:
        proc.wait(timeout=60)
    assert proc.returncode == 0, proc.stderr.read()
    with D._cache_write_lock(path, "test"):          # free again once the holder has ended
        pass
