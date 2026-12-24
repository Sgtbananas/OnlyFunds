"""Live data layer tests (no network: fake HTTP session, Binance-format messages)."""
import json
import time as _time

import numpy as np
import pandas as pd
import pytest

from core import live_data as L
from core.core_signals import generate_signals
from core.history import binance_rows_to_frame
from tests.synthetic import synthetic_regime

H = 3_600_000


class Resp:
    def __init__(self, payload, status=200, headers=None):
        self._p, self.status_code, self.headers = payload, status, headers or {}
        self.text = json.dumps(payload) if payload is not None else "x"

    def json(self):
        if self._p is None:
            raise ValueError("bad json")
        return self._p


class Session:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(responses):
    c = L.BinancePublicClient(session=Session(responses), sleep=lambda s: None, min_interval=0)
    c._synced_at = __import__("time").monotonic()     # treat the fake clock as already synced
    return c


def kline_row(t, o=100.0, h=101.0, l=99.0, c=100.5, v=10.0):
    return [t, str(o), str(h), str(l), str(c), str(v), t + H - 1, str(v * c), 5, "0", "0", "0"]


# ------------------------------------------------------------------ REST
def test_klines_drop_forming_candle_and_use_history_schema():
    now = 10 * H + 5
    rows = [kline_row(k * H) for k in range(11)]          # last one (10H) still forming at now
    c = client([Resp(rows)])
    df = c.klines("BTCUSDT", "1h", 11, now_ms=now)
    assert len(df) == 10 and df["created_at"].iloc[-1] == 9 * H
    assert list(df.columns) == list(binance_rows_to_frame(rows, "1h").columns)
    assert c.session.calls[0][0].endswith("/api/v3/klines")


def test_rate_limit_retry_after_and_weight_tracking():
    slept = []
    c = L.BinancePublicClient(session=Session([Resp({}, 429, {"Retry-After": "7"}),
                                               Resp({"serverTime": 123}, 200, {"X-MBX-USED-WEIGHT-1M": "42"})]),
                              sleep=slept.append, min_interval=0)
    assert c.server_time_ms() == 123
    assert 7.0 in slept and c.used_weight == 42 and c.stats["rate_limited"] == 1


def test_transient_errors_retried_then_raised():
    import requests
    c = client([requests.ConnectionError("x"), Resp({}, 503), Resp({}, 502)])
    with pytest.raises(L.FeedError):
        c.server_time_ms()
    assert c.stats["retries"] == 3


def test_malformed_and_client_errors_raise():
    with pytest.raises(L.FeedError):
        client([Resp(None)]).server_time_ms()
    with pytest.raises(L.FeedError):
        client([Resp({"code": -1121, "msg": "Invalid symbol."}, 400)]).book_ticker("NOPE")


def test_snapshot_spread_and_depth():
    c = client([Resp({"bidPrice": "99.9", "askPrice": "100.1", "bidQty": "2", "askQty": "3"}),
                Resp({"lastUpdateId": 1, "bids": [["99.9", "1"], ["99.0", "5"]], "asks": [["100.1", "1"], ["101", "5"]]})])
    s = L.take_snapshot(c, "BTCUSDT")
    assert s.mid == pytest.approx(100.0) and s.spread_bps == pytest.approx(20.0)
    assert s.depth_bid_usd["10bps"] == pytest.approx(99.9) and s.depth_bid_usd["50bps"] == pytest.approx(99.9)
    assert s.depth_ask_usd["50bps"] == pytest.approx(100.1)
    assert s.depth_lower_bound == {"10bps": False, "50bps": False}  # fetched book reaches 1% on both sides


def test_depth_flagged_as_lower_bound_when_book_too_short():
    c = client([Resp({"bidPrice": "99.99", "askPrice": "100.01", "bidQty": "2", "askQty": "3"}),
                Resp({"lastUpdateId": 1, "bids": [["99.99", "1"], ["99.95", "5"]], "asks": [["100.01", "1"], ["100.05", "5"]]})])
    s = L.take_snapshot(c, "BTCUSDT")
    assert s.depth_lower_bound == {"10bps": True, "50bps": True}


@pytest.mark.parametrize("bid,ask", [(0, 1), (101, 100), (100, 100)])
def test_invalid_quotes_rejected(bid, ask):
    with pytest.raises(L.FeedError):
        L.validate_quote(bid, ask)


def test_stale_quote_is_never_returned_as_current():
    lm = L.LiveMarket(["BTCUSDT"], "1h", client=client([]), max_quote_age_s=5)
    lm.quotes["BTCUSDT"] = L.MarketSnapshot("binance-ws", "BTCUSDT", L.utc_now_ms() - 60_000, 99, 101, 1, 1)
    lm.client = client([Resp({"bidPrice": "99", "askPrice": "101", "bidQty": "1", "askQty": "1"})])
    assert lm.quote("BTCUSDT").age_s() < 5          # refreshed from REST, not the 60s-old WS quote
    lm.snapshot = lambda s, with_depth=True: L.MarketSnapshot("x", s, L.utc_now_ms() - 60_000, 99, 101, 1, 1)
    with pytest.raises(L.StaleDataError):
        lm.quote("BTCUSDT")


def test_future_quote_is_refreshed_and_never_returned(monkeypatch):
    now_ms = 100_000
    monkeypatch.setattr(L, "utc_now_ms", lambda: now_ms)
    symbol = "BTCUSDT"
    lm = L.LiveMarket([symbol], "1h", client=client([
        Resp({"bidPrice": "99", "askPrice": "101", "bidQty": "1", "askQty": "1"}),
    ]))
    future = L.MarketSnapshot("binance-ws", symbol, now_ms + 3_500_000, 98, 102, 1, 1)
    lm.quotes[symbol] = future
    refreshed = lm.quote(symbol)
    assert refreshed.received_ms == now_ms
    assert refreshed.bid == 99
    assert lm.quote(symbol) is refreshed

    monkeypatch.setattr(lm, "snapshot", lambda *args, **kwargs: future)
    with pytest.raises(L.StaleDataError, match="in the future"):
        lm.quote(symbol)


# ------------------------------------------------------------------ candle buffer
def cand(t, **kw):
    d = {"created_at": t, "Open": 100, "High": 101, "Low": 99, "Close": 100.5, "Volume": 1}
    d.update(kw)
    return d


def test_buffer_rejects_malformed_duplicate_and_detects_gaps():
    b = L.CandleBuffer("X", "1h")
    assert b.add(cand(0)) == "accepted"
    assert b.add(cand(0)) == "duplicate"
    assert b.add(cand(H, High=98)) == "rejected"          # high below close
    assert b.add(cand(H + 5)) == "rejected"               # misaligned timestamp
    assert b.add(cand(H, Close=-1)) == "rejected"
    assert b.add(cand(4 * H)) == "accepted"               # 3 candles missing
    assert b.stats["missing_candles"] == 3 and b.stats["gaps"] == 1
    assert b.pending_gaps == [(H, 4 * H)] and b.missing_in_last(10) == 3
    for t in (H, 2 * H, 3 * H):
        assert b.add(cand(t)) == "backfilled"
    assert b.missing_in_last(10) == 0 and list(b.to_frame()["created_at"]) == [0, H, 2 * H, 3 * H, 4 * H]


def test_live_market_backfills_gaps_from_exchange_only():
    rows = [kline_row(k * H) for k in range(20)]
    without = [r for r in rows if r[0] not in (5 * H, 6 * H)]
    c = client([Resp(without), Resp([kline_row(5 * H), kline_row(6 * H)])])
    lm = L.LiveMarket(["BTCUSDT"], "1h", client=c, history=50)
    df = lm.refresh_candles("BTCUSDT")
    assert list(df["created_at"]) == [k * H for k in range(20)]
    assert lm.health["rest_backfills"] == 1
    assert c.session.calls[1][1]["startTime"] == 5 * H and c.session.calls[1][1]["endTime"] == 7 * H - 1


# ------------------------------------------------------------------ websocket messages
def test_ws_messages_parsed_completed_only():
    got = []
    s = L.BinanceStream(["BTCUSDT"], "1m", lambda kind, p: got.append((kind, p)))
    forming = {"stream": "btcusdt@kline_1m", "data": {"e": "kline", "E": 1, "s": "BTCUSDT", "k": {
        "t": 60_000, "T": 119_999, "s": "BTCUSDT", "i": "1m", "o": "1", "c": "2", "h": "2", "l": "1", "v": "3",
        "n": 4, "x": False, "q": "5"}}}
    closed = json.loads(json.dumps(forming))
    closed["data"]["k"]["x"] = True
    quote = {"stream": "btcusdt@bookTicker", "data": {"u": 1, "s": "BTCUSDT", "b": "99", "B": "1", "a": "100", "A": "2"}}
    for m in (forming, closed, quote):
        s.handle_raw(json.dumps(m))
    s.handle_raw("{not json")
    kinds = [k for k, _ in got]
    assert kinds == ["kline", "quote", "malformed"]
    assert got[0][1]["created_at"] == 60_000 and got[1][1]["ask"] == 100.0
    assert "btcusdt@kline_1m" in s.url and "btcusdt@bookTicker" in s.url


def test_ws_callbacks_update_market_and_health():
    lm = L.LiveMarket(["BTCUSDT"], "1h", client=client([]))
    lm._on_ws("kline", {**cand(0), "symbol": "BTCUSDT"})
    lm._on_ws("quote", {"symbol": "BTCUSDT", "bid": 99.0, "ask": 100.0, "bid_qty": 1.0, "ask_qty": 1.0})
    lm._on_ws("quote", {"symbol": "BTCUSDT", "bid": 101.0, "ask": 100.0, "bid_qty": 1.0, "ask_qty": 1.0})  # crossed
    lm._on_ws("reconnect", {})
    h = lm.feed_health()
    assert h["buffers"]["BTCUSDT"]["rows"] == 1 and h["ws_malformed"] == 1 and h["ws_reconnects"] == 1
    assert lm.quotes["BTCUSDT"].bid == 99.0


# ------------------------------------------------------------------ historical vs live consistency
def test_same_completed_candles_give_same_signals_in_both_pipelines():
    hist = synthetic_regime("switching", 900, seed=3, interval="1h")
    live = L.CandleBuffer("SYN", "1h", maxlen=5000)
    for rec in hist.to_dict("records"):                  # candles arriving one by one
        live.add(rec)
    lf = live.to_frame()
    pd.testing.assert_frame_equal(lf[["created_at", "Open", "High", "Low", "Close", "Volume"]],
                                  hist[["created_at", "Open", "High", "Low", "Close", "Volume"]].astype(
                                      {"Volume": float}), check_dtype=False)
    a, b = generate_signals(hist), generate_signals(lf)
    for col in ("signal", "confidence", "entry", "exit", "regime", "strategy", "ATR", "rsi"):
        assert (a[col].astype(str) == b[col].astype(str)).all() if a[col].dtype == object else \
            np.allclose(a[col].astype(float), b[col].astype(float), equal_nan=True), col



# ------------------------------------------------------------------ deployment hardening
def test_only_allowlisted_market_data_endpoints():
    c = client([])
    for path in ("/api/v3/order", "/api/v3/order/test", "/sapi/v1/capital/withdraw/apply", "/api/v3/account"):
        with pytest.raises(PermissionError):
            c._get(path)
    assert c.session.calls == []


class _FixedUptime:
    """live_data's view of the time module, with a deterministic monotonic clock (seconds since boot)."""

    def __init__(self, uptime_s):
        self.uptime_s = uptime_s

    def monotonic(self):
        return self.uptime_s

    def __getattr__(self, name):                       # everything else is the real time module
        return getattr(_time, name)


# The client re-syncs when its monotonic clock is more than an hour past the last sync. Setting _synced_at = 0 only
# expires the sync once the machine has been up for over an hour, so the test pins the elapsed clock and expires the
# last sync relative to it: just booted, just under an hour (the case that failed after a restart), and a month.
@pytest.mark.parametrize("uptime_s", [5.0, 59 * 60.0, 30 * 86400.0])
def test_completeness_uses_exchange_clock(monkeypatch, uptime_s):
    rows = [kline_row(k * H) for k in range(3)]
    c = client([Resp(rows), Resp({"serverTime": 3 * H + 10})])   # klines fetched first, then the clock sync
    monkeypatch.setattr(L, "time", _FixedUptime(uptime_s))       # the client's elapsed clock, not the machine's
    c._synced_at = uptime_s - 3601.0                   # the last sync expired just over an hour ago
    monkeypatch.setattr(L, "utc_now_ms", lambda: 2 * H + 10)     # local clock one hour behind the exchange
    df = c.klines("BTCUSDT", "1h", 3)
    assert len(df) == 3                                # exchange clock says all three candles are complete
    assert c.time_offset_ms == H and c._synced_at == uptime_s    # it re-synced, and recorded the sync time
    assert c.session.calls[-1][0].endswith("/api/v3/time")


def test_long_gap_backfilled_in_pages_never_fabricated():
    rows = [kline_row(k * H) for k in range(3)] + [kline_row(2500 * H)]
    page1 = [kline_row(k * H) for k in range(3, 1003)]
    page2 = [kline_row(k * H) for k in range(1003, 1500)]          # exchange has nothing after 1499
    c = client([Resp(rows), Resp(page1), Resp(page2), Resp([])])
    lm = L.LiveMarket(["BTCUSDT"], "1h", client=c, history=5000)
    df = lm.refresh_candles("BTCUSDT")
    assert len(df) == 1501 and lm.health["recovered_candles"] == 1497
    assert lm.buffers["BTCUSDT"].missing_in_last(5000) == 2500 - 1500  # still missing, not invented


# ------------------------------------------------------------------ clock sync provenance
class _Mono:
    """Controllable monotonic clock for the client's re-sync decisions."""
    def __init__(self, t):
        self.t = t

    def monotonic(self):
        return self.t

    def __getattr__(self, name):
        return getattr(_time, name)


def _expired_client(monkeypatch, responses, mono_t=100_000.0):
    c = L.BinancePublicClient(session=Session(responses), sleep=lambda s: None, min_interval=0, max_retries=1)
    mono = _Mono(mono_t)
    monkeypatch.setattr(L, "time", mono)
    monkeypatch.setattr(L, "utc_now_ms", lambda: 2 * H)
    c._synced_at = mono_t - 3601.0                     # last sync expired
    return c, mono


def test_successful_sync_marks_exchange_clock(monkeypatch):
    c, _ = _expired_client(monkeypatch, [Resp({"serverTime": 3 * H})])
    assert c.clock_source == "local-fallback"          # never synced yet
    assert c.now_ms() == 3 * H
    assert c.clock_source == "exchange-synced" and c.time_offset_ms == H
    assert c.stats["time_sync_failures"] == 0 and c.last_time_sync_error is None


def test_network_sync_failure_is_logged_counted_and_flagged(monkeypatch, caplog):
    c, _ = _expired_client(monkeypatch, [L.requests.ConnectionError("down")])
    with caplog.at_level("WARNING", logger=L.logger.name):
        assert c.now_ms() == 2 * H                     # still returns the local clock
    assert c.stats["time_sync_failures"] == 1
    assert c.clock_source == "local-fallback" and "network error" in c.last_time_sync_error
    assert any("now_ms" in r.getMessage() and "local-fallback" in r.getMessage() for r in caplog.records)


def test_failure_after_success_keeps_stale_offset(monkeypatch, caplog):
    c, mono = _expired_client(monkeypatch, [Resp({"serverTime": 3 * H}), Resp(None, status=503)])
    c.now_ms()
    mono.t += 3601.0                                   # sync expires again
    with caplog.at_level("WARNING", logger=L.logger.name):
        assert c.now_ms() == 3 * H                     # old exchange offset still applied
    assert c.clock_source == "stale-offset" and c.time_offset_ms == H
    assert c.stats["time_sync_failures"] == 1 and "HTTP 503" in c.last_time_sync_error
    assert any("stale-offset" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("payload", [{}, {"serverTime": "soon"}, {"serverTime": None}, {"serverTime": True}, []])
def test_malformed_server_time_raises_and_counts_as_sync_failure(monkeypatch, payload):
    c = client([Resp(payload)])
    with pytest.raises(L.FeedError, match="server_time_ms"):
        c.server_time_ms()
    c2, _ = _expired_client(monkeypatch, [Resp(payload)])
    assert c2.now_ms() == 2 * H
    assert c2.stats["time_sync_failures"] == 1 and "server_time_ms" in c2.last_time_sync_error
    assert c2.clock_source == "local-fallback" and c2.time_offset_ms == 0


def test_failed_sync_is_throttled_then_retried(monkeypatch):
    c, mono = _expired_client(monkeypatch, [L.requests.Timeout("t"), Resp({"serverTime": 3 * H})])
    c.now_ms()
    for _ in range(5):                                 # within the throttle window: no new requests
        mono.t += 10
        c.now_ms()
    assert len(c.session.calls) == 1 and c.stats["time_sync_failures"] == 1
    mono.t += L.SYNC_FAILURE_RETRY_S                   # window passed: one retry, which succeeds
    assert c.now_ms() == 3 * H
    assert len(c.session.calls) == 2 and c.clock_source == "exchange-synced" and c.last_time_sync_error is None


# ------------------------------------------------------------------ clock sync hardening (owner request #4)
@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan"), "inf", "-Infinity", "nan", "1e400",
                                 10 ** 400, 1e20, 0, -5, "0"])
def test_non_finite_or_out_of_range_server_time_is_a_reported_sync_failure(monkeypatch, bad):
    c = client([Resp({"serverTime": bad})])
    with pytest.raises(L.FeedError, match="server_time_ms") as info:   # never OverflowError / ValueError
        c.server_time_ms()
    assert str(bad)[:20] in str(info.value)                             # the message names the value
    c2, _ = _expired_client(monkeypatch, [Resp({"serverTime": bad})])
    assert c2.now_ms() == 2 * H                                         # local fallback, not a crash
    assert c2.stats["time_sync_failures"] == 1 and "server_time_ms" in c2.last_time_sync_error
    assert c2.clock_source == "local-fallback" and c2.time_offset_ms == 0


@pytest.mark.parametrize("good, expected", [(1_765_000_000_123, 1_765_000_000_123), ("1765000000123", 1_765_000_000_123),
                                            (1_765_000_000_123.0, 1_765_000_000_123)])
def test_valid_server_time_forms_still_accepted(good, expected):
    assert client([Resp({"serverTime": good})]).server_time_ms() == expected


def test_slow_failing_sync_is_throttled_from_when_it_ended(monkeypatch):
    c, mono = _expired_client(monkeypatch, [L.requests.Timeout("t"), Resp({"serverTime": 3 * H})])

    def slow_get(url, params=None, timeout=None, _orig=c.session.get):
        mono.t += L.SYNC_FAILURE_RETRY_S + 30          # the request hangs longer than the retry window
        return _orig(url, params=params, timeout=timeout)

    c.session.get = slow_get
    c.now_ms()
    assert c.stats["time_sync_failures"] == 1 and c._sync_failed_at == mono.t
    c.now_ms()                                         # immediately afterwards: still throttled, no new request
    assert len(c.session.calls) == 1 and c.stats["time_sync_failures"] == 1
    mono.t += L.SYNC_FAILURE_RETRY_S                   # a full window after the failed attempt ended: retried
    assert c.now_ms() == 3 * H
    assert len(c.session.calls) == 2 and c.clock_source == "exchange-synced"


def test_direct_sync_time_failure_is_recorded_and_reraised(monkeypatch, caplog):
    c, mono = _expired_client(monkeypatch, [Resp(None, status=503)])
    with caplog.at_level("WARNING", logger=L.logger.name):
        with pytest.raises(L.FeedError, match="HTTP 503"):
            c.sync_time()
    assert c.stats["time_sync_failures"] == 1 and "HTTP 503" in c.last_time_sync_error
    assert c.clock_source == "local-fallback" and c._sync_failed_at == mono.t and c.time_offset_ms == 0
    assert any("sync_time" in r.getMessage() for r in caplog.records)
    c.now_ms()                                         # the direct failure also throttles now_ms's retry
    assert len(c.session.calls) == 1 and c.stats["time_sync_failures"] == 1


def test_direct_sync_time_failure_after_success_keeps_stale_offset(monkeypatch):
    c, _ = _expired_client(monkeypatch, [Resp({"serverTime": 3 * H}), Resp({"serverTime": float("inf")})])
    assert c.sync_time() == H
    with pytest.raises(L.FeedError, match="server_time_ms"):
        c.sync_time()
    assert c.clock_source == "stale-offset" and c.time_offset_ms == H
    assert c.stats["time_sync_failures"] == 1 and "inf" in c.last_time_sync_error
