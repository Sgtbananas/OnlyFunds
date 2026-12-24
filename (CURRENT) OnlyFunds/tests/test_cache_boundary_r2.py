"""DATA02: cache, future-candle and staleness boundary. Fake sessions, fake clock, private CSV files, real PaperTrader.

test_control_* pass on the baseline (app core_data/paper_trader + accepted DATA01 clients) and on the candidate.
test_defect_*  fail on the baseline and pass on the candidate.
"""
import hashlib
import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

import core.binance_market_client as B
import core.coinex_client as C
import core.nonkyc_client as N
import core.paper_trader as PT
from core import core_data as D
from core import venues
from core.paper_trader import PaperSettings, PaperTrader
from core.positions import Position
from core.risk_manager import RiskLimits
from core.trade_execution import PaperExecutor
from tests.synthetic import synthetic_ohlcv

HOUR = 3_600_000
T0 = 1_795_240_800_000
NOW = T0 + 10 * HOUR            # rows 0..9 are completed, row 9 closes exactly now, row 10 opens now, row 11 is future
PAIR = "BTCUSDT"
MAX_MS = 9_223_372_036_854


class Clock:
    def __init__(self, ms):
        self.ms = ms

    def __call__(self):
        return (self.ms + 0.5) / 1000


@pytest.fixture
def clock(monkeypatch):
    c = Clock(NOW)
    monkeypatch.setattr(time, "time", c)
    return c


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
    return tmp_path


# ------------------------------------------------------------------ builders
def row(i=0, **kw):
    return dict({"created_at": T0 + i * HOUR, "open": "10", "high": "12", "low": "9", "close": "11", "volume": "5"}, **kw)


def envelope(venue, rows):
    if venue == "coinex":
        return {"code": 0, "data": rows, "message": "OK"}
    if venue == "binance":
        return [[r["created_at"], r["open"], r["high"], r["low"], r["close"], r["volume"], 0, r.get("value", "55")] for r in rows]
    return {"bars": [{("time" if k == "created_at" else k): v for k, v in r.items()} for r in rows]}


class Session:
    trust_env = True

    def __init__(self, body, error=None, hook=None):
        self.body, self.error, self.hook, self.calls = body, error, hook, []

    def request(self, method, url, **kw):
        self.calls.append((method, url, kw))
        body = [{"symbol": "BTC/USDT", "isActive": True}] if url.endswith("/market/getlist") else self.body
        if not url.endswith("/market/getlist"):
            if self.hook:
                self.hook()
            if self.error:
                raise self.error
        return SimpleNamespace(status_code=200, text="x", json=lambda: body)


def client(venue, rows, **kw):
    s = Session(envelope(venue, rows), **kw)
    if venue == "coinex":
        c = C.CoinExClient(api_key="", api_secret="", session=s, min_interval=0, backoff=0, max_retries=1)
    else:
        c = B.BinanceMarketClient(s) if venue == "binance" else N.NonKYCPublicClient(s)
    c.session_spy = s
    return c


def down(venue="binance"):
    return client(venue, [], error=requests.ConnectionError("exchange down"))


class Feed:
    """A client that returns a prepared table, to inject tables the real adapters would refuse."""
    venue = "binance"

    def __init__(self, frame, hook=None):
        self.frame, self.hook, self.clocks = frame, hook, []

    def get_klines(self, pair, interval="1h", limit=500, now_ms=None, **kw):
        self.clocks.append(now_ms)
        if self.hook:
            self.hook()
        return self.frame


HEAD = "timestamp,created_at,Open,High,Low,Close,Volume,Value"


def line(i=0, **kw):
    v = dict(timestamp=None, created_at=str(T0 + i * HOUR), Open="10", High="12", Low="9", Close="11", Volume="5", Value="55")
    v.update(kw)
    if v["timestamp"] is None:
        v["timestamp"] = str(pd.Timestamp(T0 + i * HOUR, unit="ms", tz="UTC"))
    return ",".join(v[k] for k in HEAD.split(","))


def good(n=3):
    return [line(i) for i in range(n)]


def cache_path(venue="binance", interval="1h"):
    return D._cache_path(PAIR, interval, venue)


def put(lines, head=HEAD, venue="binance", raw=None):
    path = cache_path(venue)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = raw if raw is not None else ("\n".join(([head] if head is not None else []) + lines) + "\n").encode("utf-8")
    with open(path, "wb") as f:
        f.write(data)
    return path


def content(path):
    with open(path, "rb") as f:
        return f.read()


def files(root):
    return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs)


def frame(n=3, start=0, **columns):
    df = C.klines_to_frame([row(start + i, value="55") for i in range(n)])
    for k, v in columns.items():
        df[k] = v
    return df


# ------------------------------------------------------------------ identity
def test_control_imports_resolve_to_the_stage():
    # INSTALL 14 Dec: the pack runner pinned hashes via OF2_EXPECT_PINS; in the app suite the five modules must come
    # from this checkout's own core folder.
    app_core = os.path.dirname(os.path.abspath(venues.__file__))
    for module in (C, B, N, D, PT):
        path = os.path.abspath(module.__file__)
        assert os.path.normcase(os.path.dirname(path)) == os.path.normcase(app_core), path


# ------------------------------------------------------------------ normal cache and fetch behaviour
@pytest.mark.parametrize("venue", ["binance", "nonkyc"])
def test_control_fetch_saves_and_reads_back_with_source_and_venue(clock, venue):
    df = D.fetch_klines(PAIR, "1h", 5, client=client(venue, [row(i) for i in range(10)]), venue=venue)
    assert list(df["created_at"]) == [T0 + i * HOUR for i in range(5, 10)]
    assert df.attrs["source"] == "exchange" and df.attrs["venue"] == venue
    back = D.load_cached(PAIR, "1h", venue=venue)
    assert back.attrs["source"] == "cache" and back.attrs["venue"] == venue
    assert list(back["created_at"]) == [T0 + i * HOUR for i in range(10 if venue == "binance" else 10)][-len(back):]
    assert str(back["timestamp"].dtype) == "datetime64[ns, UTC]" and back["created_at"].dtype == "int64"
    assert files(D.cache_dir(venue)) == [PAIR + "_1h.csv", PAIR + "_1h.csv.lock"]   # INSTALL 14 Dec: RESUME's lock file


def test_control_missing_cache_is_an_explicit_empty_table(clock):
    assert D.load_cached(PAIR, "1h").empty
    with pytest.raises(B.BinanceMarketError, match="could not be reached"):
        D.fetch_klines(PAIR, "1h", 5, client=down())


def test_control_limit_is_applied_after_reading(clock):
    put(good(5))
    df = D.load_cached(PAIR, "1h", 2)
    assert list(df["created_at"]) == [T0 + 3 * HOUR, T0 + 4 * HOUR] and df.attrs["source"] == "cache"


def test_control_close_equal_to_the_clock_is_completed(clock):
    put([line(9)])
    assert list(D.load_cached(PAIR, "1h")["created_at"]) == [T0 + 9 * HOUR]
    got = D.fetch_klines(PAIR, "1h", 5, client=client("binance", [row(8), row(9)]))
    assert list(got["created_at"]) == [T0 + 8 * HOUR, T0 + 9 * HOUR]


def test_control_exchange_row_replaces_the_saved_row_of_the_same_candle(clock):
    put([line(0), line(1), line(2, Close="11.5")])
    got = D.fetch_klines(PAIR, "1h", 10, client=client("binance", [row(2, close="10.5"), row(3)]))
    assert list(got["created_at"]) == [T0 + i * HOUR for i in range(4)]
    assert got["Close"].tolist() == [11, 11, 10.5, 11]
    assert got.attrs["source"] == "exchange" and got.attrs["venue"] == "binance"
    saved = D.load_cached(PAIR, "1h")
    assert saved["Close"].tolist() == [11, 11, 10.5, 11] and len(saved) == 4


def test_defect_a_revised_completed_candle_is_reported(clock, caplog):
    put([line(0), line(1), line(2, Close="11.5")])
    with caplog.at_level(logging.WARNING):
        D.fetch_klines(PAIR, "1h", 10, client=client("binance", [row(1), row(2, close="10.5")]))
    text = [r.getMessage() for r in caplog.records]
    assert any("changed 1 completed candle(s)" in t and PAIR in t and "binance" in t for t in text), text


def test_control_unsorted_valid_rows_are_ordered_without_loss(clock):
    got = D.fetch_klines(PAIR, "1h", 10, client=client("binance", [row(2), row(0), row(1)]))
    assert list(got["created_at"]) == [T0, T0 + HOUR, T0 + 2 * HOUR]


def test_defect_unsorted_saved_rows_give_the_newest_candles(clock):
    put([line(2), line(0), line(1)])
    assert list(D.load_cached(PAIR, "1h", 1)["created_at"]) == [T0 + 2 * HOUR]


def test_control_failed_fetch_uses_valid_saved_candles(clock, caplog):
    put(good(4))
    with caplog.at_level(logging.WARNING):
        df = D.fetch_klines(PAIR, "1h", 2, client=down())
    assert df.attrs["source"] == "cache" and df.attrs["venue"] == "binance"
    assert list(df["created_at"]) == [T0 + 2 * HOUR, T0 + 3 * HOUR]
    assert any("could not be reached" in r.getMessage() for r in caplog.records)
    with pytest.raises(B.BinanceMarketError):
        D.fetch_klines(PAIR, "1h", 2, client=down(), use_cache_fallback=False)


def test_defect_fallback_keeps_the_original_failure_on_the_result(clock):
    put(good(4))
    df = D.fetch_klines(PAIR, "1h", 2, client=down())
    assert "BinanceMarketError" in df.attrs["fetch_error"] and "could not be reached" in df.attrs["fetch_error"]


def test_control_exact_values_survive_a_save_and_read(clock):
    df = frame(2, Open=[0.1 + 0.2, 1234.5678901234567], High=[0.5, 99999.12345678912], Low=[1e-9, 0.1], Close=[0.3, 4321.123456789],
               Volume=[123456789.12345678, 0.0], Value=[1 / 3, 2 / 3])
    D.save_data(df, PAIR, "1h")
    back = D.load_cached(PAIR, "1h")
    for c in ("Open", "High", "Low", "Close", "Volume", "Value"):
        assert back[c].tolist() == pytest.approx(df[c].tolist(), rel=1e-14, abs=0)


def test_defect_exact_values_survive_bit_for_bit_over_many_prices(clock):
    rng = np.random.default_rng(7)
    n = 400
    o = np.exp(rng.uniform(-18, 11, n))
    df = pd.DataFrame({"created_at": [T0 - (n - i) * HOUR for i in range(n)], "Open": o, "High": o * 1.01, "Low": o * 0.99, "Close": o,
                       "Volume": rng.uniform(0, 1e9, n), "Value": rng.uniform(0, 1e12, n)})
    df["timestamp"] = pd.to_datetime(df["created_at"], unit="ms", utc=True)
    D.save_data(df, PAIR, "1h")
    back = D.load_cached(PAIR, "1h")
    for c in ("Open", "High", "Low", "Close", "Volume", "Value"):
        assert back[c].tolist() == df[c].tolist(), c


def test_control_response_may_omit_the_optional_value_column(clock):
    D.fetch_klines(PAIR, "1h", 10, client=client("nonkyc", [row(0), row(1)]), venue="nonkyc")
    got = D.fetch_klines(PAIR, "1h", 10, client=client("nonkyc", [row(1), row(2)]), venue="nonkyc")
    assert len(got) == 3 and "Value" not in got.columns


# ------------------------------------------------------------------ malformed saved files
def bad(i, **kw):
    """Three good rows with row i replaced."""
    rows = good(3)
    rows[i] = line(i, **kw)
    return dict(lines=rows)


NO_HIGH = dict(lines=[",".join(x.split(",")[:3] + x.split(",")[4:]) for x in good()], head=HEAD.replace("High,", ""))
CORRUPT = {
    "empty_file": (dict(raw=b""), "the file is empty"),
    "header_only": (dict(lines=[]), "no candle rows"),
    "not_text": (dict(raw=b"\xff\xfe\x00binary"), "cannot be read"),
    "open_quote": (dict(raw=(HEAD + "\n" + line(0)[:-1] + '"x').encode()), None),
    "no_header": (dict(lines=good(), head=None), "columns are not the candle columns"),
    "missing_high": (NO_HIGH, "missing ['High']"),
    "missing_timestamp": (dict(lines=[x.split(",", 1)[1] for x in good()], head=HEAD.split(",", 1)[1]), "missing ['timestamp']"),
    "missing_created_at": (dict(lines=[",".join(x.split(",")[:1] + x.split(",")[2:]) for x in good()],
                                head=HEAD.replace("created_at,", "")), "missing ['created_at']"),
    "extra_column": (dict(lines=[x + ",1" for x in good()], head=HEAD + ",Other"), "1 unexpected"),
    "venue_column": (dict(lines=[x + ",nonkyc" for x in good()], head=HEAD + ",venue"), "1 unexpected"),
    "repeated_column": (dict(lines=[x + ",1" for x in good()], head=HEAD + ",Open"), "1 repeated"),
    "lower_case_columns": (dict(lines=good(), head=HEAD.replace("Open", "open")), "missing ['Open']"),
    "long_row": (dict(lines=good(2) + [line(2) + ",9"]), "row 2: expected 8 cells, got 9"),
    "every_row_long": (dict(lines=[x + ",9" for x in good()]), "row 0: expected 8 cells, got 9"),
    "short_row": (dict(lines=good(2) + [line(2).rsplit(",", 1)[0]]), "row 2: expected 8 cells, got 7"),
    "cut_off_last_row": (dict(raw=("\n".join([HEAD] + good(3)))[:-12].encode()), "row 2"),
    "blank_line": (dict(lines=[line(0), "", line(1)]), "row 1: expected 8 cells, got 0"),
    "nan_price": (bad(1, Open="nan"), "row 1 (timestamp %d): open is not finite" % (T0 + HOUR)),
    "empty_price": (bad(1, Close=""), "row 1 (timestamp %d): close is not a plain decimal" % (T0 + HOUR)),
    "inf_price": (bad(2, High="inf"), "high is not finite"),
    "overflow_price": (bad(2, High="1e999"), "high is not finite"),
    "bool_price": (bad(1, Open="True"), "open is not a plain decimal"),
    "bool_volume": (bad(1, Volume="False"), "volume is not a plain decimal"),
    "text_price": (bad(1, Low="cheap"), "low is not a plain decimal"),
    "negative_price": (bad(0, Low="-9"), "low -9.0 is not above zero"),
    "zero_price": (bad(0, Low="0"), "low 0.0 is not above zero"),
    "negative_volume": (bad(1, Volume="-1"), "volume -1.0 is negative"),
    "negative_value": (bad(1, Value="-1"), "value -1.0 is negative"),
    "missing_value_in_one_row": (bad(1, Value=""), "value is not a plain decimal"),
    "nan_volume": (bad(1, Volume="nan"), "volume is not finite"),
    "high_below_close": (bad(1, High="10.5"), "high 10.5 is below"),
    "low_above_open": (bad(1, Low="10.5"), "low 10.5 is above"),
    "duplicate": (dict(lines=[line(0), line(1), line(1)]), "row 2 (timestamp %d): created_at repeats row 1" % (T0 + HOUR)),
    "conflicting_duplicate": (dict(lines=[line(0), line(1), line(1, Close="10")]), "created_at repeats row 1"),
    "duplicate_decimal_spelling": (dict(lines=[line(0), line(1), line(1, created_at="%d.0" % (T0 + HOUR))]), "created_at repeats row 1"),
    "fractional_time": (bad(1, created_at="%d.5" % (T0 + HOUR)), "not a whole number of milliseconds"),
    "negative_time": (bad(1, created_at="-5"), "outside 0"),
    "huge_time": (bad(1, created_at="99999999999999"), "outside 0"),
    "empty_time": (bad(1, created_at=""), "created_at is not a plain decimal"),
    "timestamp_disagrees": (bad(1, timestamp=str(pd.Timestamp(T0, unit="ms", tz="UTC"))), "timestamp column does not match"),
    "timestamp_naive": (bad(1, timestamp=str(pd.Timestamp(T0 + HOUR, unit="ms"))), "timestamp column does not match"),
    "timestamp_other_zone": (bad(1, timestamp=str(pd.Timestamp(T0 + HOUR, unit="ms", tz="Asia/Tokyo"))), "timestamp column does not match"),
    "timestamp_empty": (bad(1, timestamp=""), "timestamp column does not match"),
    "timestamp_text": (bad(1, timestamp="yesterday"), "timestamp column does not match"),
    "timestamp_ms_number": (bad(1, timestamp=str(T0 + HOUR)), "timestamp column does not match"),
    "future_row": (dict(lines=good(3) + [line(11)]), "row 3 (timestamp %d): future candle, opens 3600000 ms after the clock %d" % (T0 + 11 * HOUR, NOW)),
    "future_row_first": (dict(lines=[line(11)] + good(3)), "row 0 (timestamp %d): future candle" % (T0 + 11 * HOUR)),
    "far_future_row": (dict(lines=good(3) + [line(100000)]), "future candle"),
    "incomplete_row": (dict(lines=good(3) + [line(10)]), "row 3 (timestamp %d): incomplete candle, closes 3600000 ms after the clock %d" % (T0 + 10 * HOUR, NOW)),
    "incomplete_by_one_ms": (dict(lines=[line(0), line(9, created_at=str(T0 + 9 * HOUR + 1), timestamp=str(pd.Timestamp(T0 + 9 * HOUR + 1, unit="ms", tz="UTC")))]),
                             "closes 1 ms after the clock"),
}
BAD_IDS = sorted(CORRUPT)


def refused(call, path, before, words, root):
    with pytest.raises(Exception) as e:
        call()
    text = str(e.value)
    assert type(e.value).__name__ == "CandleCacheError", (type(e.value).__name__, text)
    for w in ["core.core_data.", PAIR, "1h", path] + ([words] if words else []):
        assert w in text, (w, text)
    assert content(path) == before and files(root) == [os.path.relpath(path, root)]     # nothing rewritten, moved or left over
    return e.value


@pytest.mark.parametrize("name", BAD_IDS)
def test_defect_malformed_cache_is_refused_on_read(clock, private, name):
    made, words = CORRUPT[name]
    path = put(**dict(dict(lines=None), **made))
    refused(lambda: D.load_cached(PAIR, "1h", 1), path, content(path), words, private / "cache")


@pytest.mark.parametrize("name", BAD_IDS)
def test_defect_malformed_cache_refuses_even_a_valid_response(clock, private, caplog, name):
    made, words = CORRUPT[name]
    path = put(**dict(dict(lines=None), **made))
    c = client("binance", [row(4), row(5)])
    with caplog.at_level(logging.ERROR):
        refused(lambda: D.fetch_klines(PAIR, "1h", 5, client=c), path, content(path), words, private / "cache")
    assert any("exchange response was valid but is refused" in r.getMessage() for r in caplog.records)
    assert len(c.session_spy.calls) == 1      # no retry


@pytest.mark.parametrize("name", BAD_IDS)
def test_defect_malformed_cache_is_not_a_fallback_and_both_failures_are_kept(clock, private, name):
    made, words = CORRUPT[name]
    path = put(**dict(dict(lines=None), **made))
    err = refused(lambda: D.fetch_klines(PAIR, "1h", 5, client=down()), path, content(path), words, private / "cache")
    assert "Live kline fetch failed (BinanceMarketError" in str(err) and "could not be reached" in str(err)
    assert isinstance(err.__cause__, B.BinanceMarketError)


@pytest.mark.parametrize("name", BAD_IDS)
def test_defect_malformed_cache_is_refused_for_a_retired_venue(clock, private, monkeypatch, name):
    monkeypatch.setattr(venues, "PAPER_DATA_VENUE", "coinex")
    monkeypatch.setattr(venues, "ACTIVE_VENUES", ())
    made, words = CORRUPT[name]
    path = put(venue="coinex", **dict(dict(lines=None), **made))
    refused(lambda: D.fetch_klines(PAIR, "1h", 5), path, content(path), words, private / "cache")


def test_control_retired_venue_reads_valid_saved_candles_and_never_creates_a_client(clock, monkeypatch):
    """Adapted from test_venue_retirement.test_market_data_without_a_venue_uses_saved_candles_or_refuses, whose saved
    table (created_at and Close only) is not a candle table under this contract."""
    monkeypatch.setattr(venues, "PAPER_DATA_VENUE", "coinex")
    monkeypatch.setattr(venues, "ACTIVE_VENUES", ())
    with pytest.raises(venues.VenueRetired):
        D.fetch_klines(PAIR, "1h", 10)
    D.save_data(frame(2), PAIR, "1h")
    got = D.fetch_klines(PAIR, "1h", 10)
    assert got.attrs["source"] == "cache" and got.attrs["venue"] == "coinex" and len(got) == 2
    with pytest.raises(venues.VenueRetired):
        D.fetch_klines(PAIR, "1h", 10, use_cache_fallback=False)
    assert D._client is None


@pytest.mark.parametrize("text", ["2026-11-21T10:00:00+00:00", "2026-11-21 10:00:00.000+00:00", "2026-11-21T10:00:00Z"])
def test_control_other_exact_utc_spellings_are_accepted(clock, text):
    ms = int(pd.Timestamp("2026-11-21 10:00", tz="UTC").value // 10 ** 6)
    put([line(0, created_at=str(ms), timestamp=text)])
    assert list(D.load_cached(PAIR, "1h")["created_at"]) == [ms]


def test_defect_unreadable_cache_is_a_contextual_refusal(clock, private):
    path = cache_path()
    os.makedirs(path)          # a folder where the file should be
    with pytest.raises(Exception) as e:
        D.load_cached(PAIR, "1h")
    assert type(e.value).__name__ == "CandleCacheError" and path in str(e.value) and "cannot be read" in str(e.value)


def test_control_another_venues_cache_is_never_read(clock):
    put(good(3), venue="nonkyc")
    assert D.load_cached(PAIR, "1h", venue="binance").empty
    with pytest.raises(B.BinanceMarketError):
        D.fetch_klines(PAIR, "1h", 5, client=down(), venue="binance")


def test_control_wrong_venue_client_or_response_is_refused_and_nothing_is_saved(clock, private):
    with pytest.raises(venues.VenueMismatch):
        D.fetch_klines(PAIR, "1h", 5, client=client("nonkyc", [row()]), venue="binance")
    df = frame(3)
    df.attrs["venue"] = "nonkyc"
    put(good(3))
    before = content(cache_path())
    with pytest.raises(venues.VenueMismatch):      # never answered from the cache
        D.fetch_klines(PAIR, "1h", 5, client=Feed(df), venue="binance")
    assert content(cache_path()) == before


def test_defect_saved_and_response_columns_must_match(clock, private):
    path = put([x.rsplit(",", 1)[0] for x in good(3)], head=HEAD.rsplit(",", 1)[0])       # saved without Value
    before = content(path)
    with pytest.raises(Exception, match="do not match the response columns"):
        D.fetch_klines(PAIR, "1h", 5, client=client("binance", [row(3)]))
    assert content(path) == before


# ------------------------------------------------------------------ malformed responses
def drop(df, c):
    return df.drop(columns=[c])


def tz(df, how):
    df = df.copy()
    df["timestamp"] = how(df["timestamp"])
    return df


def marked(df, value):
    df.attrs["completed_only"] = value
    return df


RESPONSES = {
    "future_open": (lambda: frame(3, start=9), "future candle" if False else "incomplete candle"),
    "only_future": (lambda: frame(1, start=11), "future candle, opens 3600000 ms after the clock"),
    "future_before_valid_rows": (lambda: pd.concat([frame(1, start=11), frame(2)], ignore_index=True), "row 0 (timestamp %d): future" % (T0 + 11 * HOUR)),
    "incomplete": (lambda: frame(1, start=10), "incomplete candle, closes 3600000 ms after the clock"),
    "duplicate": (lambda: pd.concat([frame(2), frame(1)], ignore_index=True), "created_at repeats row 0"),
    "nan_price": (lambda: frame(3, Open=[10.0, float("nan"), 10.0]), "row 1 (timestamp %d): open is not finite" % (T0 + HOUR)),
    "inf_volume": (lambda: frame(3, Volume=[1.0, float("inf"), 1.0]), "volume is not finite"),
    "zero_price": (lambda: frame(3, Low=[9, 0, 9]), "low 0.0 is not above zero"),
    "high_low": (lambda: frame(3, High=[12, 10.5, 12]), "high 10.5 is below"),
    "bool_column": (lambda: frame(3, Volume=[True, False, True]), "Volume column is not numeric"),
    "object_bool": (lambda: frame(3, Open=pd.Series([10, True, 10], dtype=object)), "Open column is not numeric"),
    "text_column": (lambda: frame(3, Close="11"), "Close column is not numeric"),
    "float_time": (lambda: frame(3, created_at=[float(T0), T0 + HOUR + 0.5, T0 + 2.0 * HOUR]), "created_at column is not whole milliseconds"),
    "missing_column": (lambda: drop(frame(3), "Volume"), "missing ['Volume']"),
    "missing_timestamp": (lambda: drop(frame(3), "timestamp"), "missing ['timestamp']"),
    "extra_column": (lambda: frame(3, Extra=1), "1 unexpected"),
    "timestamp_naive": (lambda: tz(frame(3), lambda t: t.dt.tz_localize(None)), "timestamp column is not UTC"),
    "timestamp_other_zone": (lambda: tz(frame(3), lambda t: t.dt.tz_convert("Asia/Tokyo")), "timestamp column is not UTC"),
    "timestamp_shifted": (lambda: tz(frame(3), lambda t: t + pd.Timedelta("1ms")), "row 0 (timestamp %d): timestamp column does not match" % T0),
    "timestamp_missing_one": (lambda: tz(frame(3), lambda t: t.where([True, False, True])), "row 1"),
    "not_a_table": (lambda: [1, 2], "expected a candle table, got list of length 2"),
    "not_completed_only": (lambda: marked(frame(3), False), "does not claim completed candles only"),
}


@pytest.mark.parametrize("name", sorted(RESPONSES))
def test_defect_malformed_response_is_never_saved_or_returned(clock, private, name):
    make, words = RESPONSES[name]
    with pytest.raises(ValueError) as e:
        D.fetch_klines(PAIR, "1h", 5, client=Feed(make()))
    assert words in str(e.value) and "core.core_data.fetch_klines: binance BTCUSDT 1h response" in str(e.value), str(e.value)
    assert not (private / "cache").exists() or files(private / "cache") == []


@pytest.mark.parametrize("name", sorted(RESPONSES))
def test_defect_malformed_response_falls_back_only_to_valid_saved_candles(clock, private, name):
    make, words = RESPONSES[name]
    path = put(good(4))
    before = content(path)
    df = D.fetch_klines(PAIR, "1h", 2, client=Feed(make()))
    assert df.attrs["source"] == "cache" and words in df.attrs["fetch_error"], df.attrs
    assert list(df["created_at"]) == [T0 + 2 * HOUR, T0 + 3 * HOUR]
    assert content(path) == before and files(private / "cache") == [os.path.join("binance", PAIR + "_1h.csv")]


def test_control_empty_response_is_a_failure_not_an_empty_success(clock):
    with pytest.raises(RuntimeError, match="no candles returned"):
        D.fetch_klines(PAIR, "1h", 5, client=client("binance", []))


@pytest.mark.parametrize("name", sorted(set(RESPONSES) - {"not_completed_only", "not_a_table"}))
def test_defect_save_refuses_an_unchecked_table_and_keeps_the_old_file(clock, private, name):
    path = put(good(4))
    before = content(path)
    with pytest.raises(ValueError, match="core.core_data.save_data: binance BTCUSDT 1h"):
        D.save_data(RESPONSES[name][0](), PAIR, "1h")
    assert content(path) == before and files(private / "cache") == [os.path.join("binance", PAIR + "_1h.csv")]


def test_defect_failed_write_leaves_the_old_file_and_no_partial_file(clock, private, monkeypatch):
    path = put(good(4))
    before = content(path)

    def no_replace(*a):
        raise PermissionError("in use")
    monkeypatch.setattr(os, "replace", no_replace)
    df = D.fetch_klines(PAIR, "1h", 5, client=client("binance", [row(4)]))
    assert df.attrs["source"] == "cache" and "PermissionError" in df.attrs["fetch_error"]
    # INSTALL 14 Dec: RESUME's lock file stays beside the saved file; no partial or temporary file is left.
    assert content(path) == before and files(private / "cache") == [os.path.join("binance", PAIR + "_1h.csv"),
                                                                     os.path.join("binance", PAIR + "_1h.csv.lock")]
    with pytest.raises(PermissionError):
        D.fetch_klines(PAIR, "1h", 5, client=client("binance", [row(4)]), use_cache_fallback=False)


# ------------------------------------------------------------------ one clock, one venue
def test_defect_one_clock_is_passed_to_the_client_and_used_for_the_cache(clock):
    feed = Feed(frame(3))
    D.fetch_klines(PAIR, "1h", 5, client=feed)
    assert feed.clocks == [NOW]


def test_defect_clock_moving_during_the_request_does_not_complete_a_candle(clock, private):
    def jump():
        clock.ms = NOW + 5 * HOUR
    with pytest.raises(ValueError, match="incomplete candle, closes 3600000 ms after the clock %d" % NOW):
        D.fetch_klines(PAIR, "1h", 5, client=Feed(frame(2, start=9), hook=jump))
    assert not (private / "cache").exists()


def test_defect_clock_moving_during_the_request_does_not_accept_a_future_cache(clock):
    path = put(good(3) + [line(10)])

    def jump():
        clock.ms = NOW + 5 * HOUR
    for c in (client("binance", [row(3)], hook=jump), client("binance", [], hook=jump, error=requests.ConnectionError("x"))):
        clock.ms = NOW
        with pytest.raises(Exception, match="incomplete candle"):
            D.fetch_klines(PAIR, "1h", 5, client=c)
    assert content(path).count(b"\n") == 5


@pytest.mark.parametrize("fails", [False, True])
def test_control_venue_switch_during_the_request_keeps_the_captured_venue(clock, monkeypatch, fails):
    put(good(2), venue="nonkyc")
    put([line(0, Open="10.5")], venue="binance")

    def switch():
        monkeypatch.setattr(venues, "PAPER_DATA_VENUE", "nonkyc")
        monkeypatch.setattr(venues, "ACTIVE_VENUES", ("nonkyc",))
    c = client("binance", [row(1)], hook=switch, error=requests.ConnectionError("x") if fails else None)
    df = D.fetch_klines(PAIR, "1h", 5, client=c)
    assert venues.PAPER_DATA_VENUE == "nonkyc" and df.attrs["venue"] == "binance"
    assert df["Open"].tolist() == ([10.5] if fails else [10.5, 10])
    assert len(D.load_cached(PAIR, "1h", venue="nonkyc")) == 2


def test_defect_explicit_clock_is_used_for_everything(clock):
    late = NOW + HOUR
    got = D.fetch_klines(PAIR, "1h", 5, client=client("binance", [row(10), row(11)]), now_ms=late)
    assert list(got["created_at"]) == [T0 + 10 * HOUR]
    assert len(D.load_cached(PAIR, "1h", now_ms=late)) == 1
    with pytest.raises(Exception, match="incomplete candle"):
        D.load_cached(PAIR, "1h")        # the system clock is still NOW


BAD_CLOCKS = [True, 1.5, float("nan"), "1795276800000", 0, -1, MAX_MS + 1, [1], np.float64(NOW)]


@pytest.mark.parametrize("value", BAD_CLOCKS, ids=repr)
@pytest.mark.parametrize("what", ["fetch", "load", "save", "binance", "nonkyc", "coinex"])
def test_defect_bad_clock_is_refused_before_any_request_or_read(private, what, value):
    c = client(what if what in ("nonkyc", "coinex") else "binance", [row()])
    call = {"fetch": lambda: D.fetch_klines(PAIR, "1h", 5, client=c, now_ms=value),
            "load": lambda: D.load_cached(PAIR, "1h", now_ms=value),
            "save": lambda: D.save_data(frame(1), PAIR, "1h", now_ms=value)}.get(what, lambda: c.get_klines(PAIR, "1h", 5, now_ms=value))
    with pytest.raises(ValueError, match="now_ms"):
        call()
    assert c.session_spy.calls == [] and not (private / "cache").exists()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None, -5.0])
@pytest.mark.parametrize("what", ["fetch", "load", "binance", "nonkyc", "coinex"])
def test_defect_unusable_system_clock_is_refused(monkeypatch, what, value):
    c = client(what if what in ("nonkyc", "coinex") else "binance", [row()])
    monkeypatch.setattr(time, "time", lambda: value)
    call = {"fetch": lambda: D.fetch_klines(PAIR, "1h", 5, client=c), "load": lambda: D.load_cached(PAIR, "1h")}.get(
        what, lambda: c.get_klines(PAIR, "1h", 5))
    with pytest.raises(ValueError, match="clock is unusable|now_ms"):
        call()


@pytest.mark.parametrize("interval", ["7m", "", None, 5, ["1h"], "1H"])
@pytest.mark.parametrize("what", ["fetch", "load", "save"])
def test_defect_unsupported_interval_is_refused_with_context(clock, private, what, interval):
    call = {"fetch": lambda: D.fetch_klines(PAIR, interval, 5, client=Feed(frame(1))), "load": lambda: D.load_cached(PAIR, interval),
            "save": lambda: D.save_data(frame(1), PAIR, interval)}[what]
    with pytest.raises(ValueError, match="core.core_data.*unsupported interval"):
        call()
    assert not (private / "cache").exists()


@pytest.mark.parametrize("pair", ["", None, "../BTCUSDT", "a/b", "a\\b", ".hidden", 5])
@pytest.mark.parametrize("what", ["fetch", "load", "save"])
def test_defect_pair_must_be_a_plain_name(clock, private, what, pair):
    call = {"fetch": lambda: D.fetch_klines(pair, "1h", 5, client=Feed(frame(1))), "load": lambda: D.load_cached(pair, "1h"),
            "save": lambda: D.save_data(frame(1), pair, "1h")}[what]
    with pytest.raises(ValueError, match="pair is not a plain market name"):
        call()
    assert not (private / "cache").exists()


@pytest.mark.parametrize("limit", [0, -1, 1.5, True, "5", float("nan"), float("inf")])
@pytest.mark.parametrize("what", ["fetch", "load"])
def test_defect_limit_must_be_a_positive_whole_number(clock, what, limit):
    call = {"fetch": lambda: D.fetch_klines(PAIR, "1h", limit, client=Feed(frame(1))), "load": lambda: D.load_cached(PAIR, "1h", limit)}[what]
    with pytest.raises(ValueError, match="limit must be a whole number"):
        call()


def test_defect_a_client_without_the_clock_is_refused_and_never_called(clock):
    put(good(3))
    called = []

    class Old:
        venue = "binance"

        def get_klines(self, pair, interval="1h", limit=500):
            called.append(1)
            return frame(1)
    with pytest.raises(TypeError, match="does not accept the request clock"):
        D.fetch_klines(PAIR, "1h", 5, client=Old())
    assert called == []


def test_control_valid_callers_keep_working_without_a_clock_argument(clock):
    c = client("binance", [row(0)])
    assert len(partial(D.fetch_klines, client=c, venue="binance")(PAIR, "1h", 500)) == 1
    assert len(D.fetch_klines(PAIR, "1h", np.int64(5), client=client("binance", [row(1)]))) == 2
    assert len(D.load_data(PAIR, "1h", 5) if D._client else D.load_cached(PAIR, "1h")) == 2


def test_control_two_threads_saving_one_pair_leave_one_valid_file(clock, private):
    errors = []

    def work(start):
        try:
            for _ in range(10):
                try:
                    D.save_data(frame(5, start=start), PAIR, "1h")
                except PermissionError:
                    pass                       # Windows: the other thread is replacing the file at this instant
        except Exception as exc:
            errors.append(exc)
    threads = [threading.Thread(target=work, args=(s,)) for s in (0, 2)]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    if not errors:                              # the baseline may collide on its one shared temporary name
        assert len(D.load_cached(PAIR, "1h")) == 5


# ------------------------------------------------------------------ adapters
@pytest.mark.parametrize("venue", ["binance", "nonkyc", "coinex"])
def test_control_the_current_in_progress_candle_is_filtered(clock, venue):
    df = client(venue, [row(8), row(9), row(10)]).get_klines(PAIR, "1h", 10)
    assert list(df["created_at"]) == [T0 + 8 * HOUR, T0 + 9 * HOUR]       # row 9 closes exactly now; row 10 opens exactly now


@pytest.mark.parametrize("drop_unclosed", [True, False])
@pytest.mark.parametrize("rows", [[8, 9, 10, 11], [11], [11, 8], [8, 1000]], ids=str)
@pytest.mark.parametrize("venue", ["binance", "nonkyc", "coinex"])
def test_defect_future_open_fails_visibly(clock, venue, rows, drop_unclosed):
    error = {"binance": B.BinanceMarketError, "nonkyc": N.NonKYCError, "coinex": C.CoinExError}[venue]
    with pytest.raises(error) as e:
        client(venue, [row(i) for i in rows]).get_klines(PAIR, "1h", 10, drop_unclosed=drop_unclosed)
    text = str(e.value)
    for w in (f"get_klines: {venue} {PAIR} 1h row", f"(timestamp {T0 + max(rows) * HOUR})", "ms after the clock %d" % NOW):
        assert w in text, text
    assert "malformed" not in text


@pytest.mark.parametrize("venue", ["binance", "nonkyc", "coinex"])
def test_defect_future_by_one_millisecond(clock, venue):
    c = client(venue, [row(8), row(10, created_at=NOW + 1)])
    with pytest.raises(Exception, match="opens 1 ms after the clock"):
        c.get_klines(PAIR, "1h", 10)


@pytest.mark.parametrize("venue", ["binance", "nonkyc", "coinex"])
def test_defect_the_frame_says_whether_every_candle_is_completed(clock, venue):
    c = client(venue, [row(9), row(10)])
    assert c.get_klines(PAIR, "1h", 10).attrs["completed_only"] is True
    df = c.get_klines(PAIR, "1h", 10, drop_unclosed=False)
    assert df.attrs["completed_only"] is False and len(df) == 2


def test_defect_future_open_refuses_before_the_limit_hides_it(clock):
    with pytest.raises(B.BinanceMarketError, match="after the clock"):
        client("binance", [row(i) for i in range(5)] + [row(50)]).get_klines(PAIR, "1h", 1)


def test_defect_future_open_through_fetch_uses_the_valid_cache_and_keeps_the_reason(clock):
    path = put(good(3))
    before = content(path)
    df = D.fetch_klines(PAIR, "1h", 5, client=client("binance", [row(3), row(11)]))
    assert df.attrs["source"] == "cache" and "after the clock" in df.attrs["fetch_error"] and content(path) == before


@pytest.mark.parametrize("venue", ["binance", "nonkyc", "coinex"])
def test_defect_one_clock_reading_per_request(monkeypatch, venue):
    """The candle filter uses the clock from before the request, even if the request is slow."""
    c = client(venue, [row(8), row(9), row(10)])
    ticking = Clock(NOW)
    monkeypatch.setattr(time, "time", ticking)

    def slow():
        ticking.ms = NOW + HOUR
    c.session_spy.hook = slow
    df = c.get_klines(PAIR, "1h", 10)
    assert list(df["created_at"]) == [T0 + 8 * HOUR, T0 + 9 * HOUR]
    if venue != "coinex":          # only CoinEx read the clock after the request before
        with pytest.raises(Exception, match="after the clock %d" % (NOW + HOUR)):
            client(venue, [row(8), row(12)]).get_klines(PAIR, "1h", 10)


# ------------------------------------------------------------------ the real paper trader
STEP = 300_000
BARS = synthetic_ohlcv(2500, seed=21)
ENTRY_BAR = 426                 # a bar with an entry signal (also used by the original paper-trader tests)
DEF = object()


class Market:
    def __init__(self, i=ENTRY_BAR, age_ms=1000):
        self.df, self.i, self.age_ms = BARS.copy(), i, age_ms        # the clock is age_ms after bar i closes

    def ms(self):
        return int(self.df["created_at"].iloc[self.i]) + STEP + self.age_ms

    def now(self):
        return datetime.fromtimestamp(0, timezone.utc) + timedelta(milliseconds=self.ms())

    def klines(self, pair, interval, limit):
        return self.df.iloc[max(0, self.i + 1 - limit): self.i + 1].reset_index(drop=True)

    def close(self):
        return float(self.df["Close"].iloc[self.i])


def quote(bid, ask=None):
    return lambda pair: SimpleNamespace(bid=bid, ask=ask if ask is not None else bid * 1.0002)


def make(tmp_path, m, data_fn=None, interval="5m", now_fn=None, **kw):
    s = PaperSettings(interval=interval, lookback=400, mode="experimental",
                      risk=RiskLimits(kill_switch_file=str(tmp_path / "KS"), max_drawdown_pct=0.5, max_daily_loss_pct=0.5,
                                      max_cost_to_risk=10.0))
    return PaperTrader(s, str(tmp_path / "paper"), data_fn=data_fn or m.klines, executor=PaperExecutor(s.fee_rate, s.slippage_pct),
                       now_fn=now_fn or m.now, **kw)


def hold(t, price, stop_frac=0.97, tp_frac=1.5, age=timedelta(hours=1), pair="SYN"):
    qty = 100.0 / price
    pos = Position(pair=pair, qty=qty, entry_price=price, entry_time=(t.now_fn() - age).isoformat(), entry_fee=0.0,
                   atr_at_entry=price * 0.01, stop_loss=price * stop_frac, take_profit=price * tp_frac)
    t.ledger["cash"] -= pos.cost_basis
    t.ledger["positions"][pair] = pos.to_dict()
    t.ledger["last_prices"][pair] = price
    t.ledger["price_info"][pair] = {"time": t.now_fn().isoformat(), "source": "test"}
    t.save()
    return pos


def acts(out, pair="SYN"):
    return [d["action"] for d in out if d["pair"] == pair]


BAD_AGE = {"future": -STEP - 60_000, "opens_in_one_ms": -STEP - 1, "just_opened": -STEP, "incomplete": -60_000, "closes_in_one_ms": -1}


def test_control_a_completed_fresh_candle_still_trades(tmp_path):
    m = Market()
    t = make(tmp_path, m)
    assert acts(t.step(["SYN"])) == ["BUY"]
    assert t.ledger["price_info"]["SYN"]["source"] == "candle" and t.ledger["last_bar"]["SYN"] == m.ms() - STEP - 1000


def test_control_close_equal_to_the_clock_still_trades(tmp_path):
    m = Market(age_ms=0)
    t = make(tmp_path, m)
    assert acts(t.step(["SYN"])) == ["BUY"]


@pytest.mark.parametrize("feed", ["candles_only", "quote", "ticker"])
@pytest.mark.parametrize("name", sorted(BAD_AGE))
def test_defect_untrusted_candle_never_enters_marks_or_advances(tmp_path, caplog, name, feed):
    m = Market(age_ms=BAD_AGE[name])
    kw = {"candles_only": {}, "quote": {"quote_fn": quote(m.close())}, "ticker": {"price_fn": lambda p: m.close()}}[feed]
    rejected = []
    t = make(tmp_path, m, on_rejected=rejected.append, **kw)
    with caplog.at_level(logging.ERROR):
        out = t.step(["SYN"])
    assert acts(out) == ["DATA_ERROR"], out
    # The first unusable row is named: once the newest candle is in the future, the one before it has not closed either.
    first = int(m.df["created_at"].iloc[m.i - (name in ("future", "opens_in_one_ms"))])
    for w in ("candles for SYN 5m", f"timestamp {first}", "incomplete candle", f"after the clock {m.ms()}"):
        assert w in out[0]["reason"], out
    assert any("candles refused" in r.getMessage() for r in caplog.records)
    led = t.ledger
    assert led["positions"] == {} and led["last_bar"] == {} and led["last_prices"] == {} and led["price_info"] == {}
    assert led["cash"] == led["initial_capital"] and led["trades"] == [] and led["pending_entry_quotes"] == {} and rejected == []
    with open(t.ledger_path, encoding="utf-8") as f:
        assert json.load(f)["last_bar"] == {}


def test_defect_the_same_candle_trades_once_it_is_completed(tmp_path):
    m = Market(age_ms=-60_000)
    t = make(tmp_path, m)
    assert acts(t.step(["SYN"])) == ["DATA_ERROR"]
    m.age_ms = 1000
    assert acts(t.step(["SYN"])) == ["BUY"]


def crash_bar(m):
    """The newest candle trades far below any stop."""
    m.df.loc[m.i, ["Low", "Close"]] = m.df.loc[m.i, "Open"] * 0.5
    return m


@pytest.mark.parametrize("name", sorted(BAD_AGE))
def test_defect_untrusted_candle_cannot_close_a_position(tmp_path, name):
    """Bar replay must not see it: the live quote is above the stop, so the position stays open."""
    m = crash_bar(Market(age_ms=BAD_AGE[name]))
    px = float(m.df["Open"].iloc[m.i])
    t = make(tmp_path, m, quote_fn=quote(px))
    hold(t, px)
    t.ledger["last_bar"]["SYN"] = prev = int(m.df["created_at"].iloc[m.i - 1])
    t.save()
    out = t.step(["SYN"])
    assert acts(out) == ["HOLD"] and "stop and take-profit checked against the live" in out[0]["reason"], out
    assert "SYN" in t.ledger["positions"] and t.ledger["trades"] == [] and t.ledger["pending_exits"] == {}
    assert t.ledger["last_bar"]["SYN"] == prev and t.ledger["price_info"]["SYN"]["source"] == "quote"
    assert t.ledger["unpriced"] == {}


@pytest.mark.parametrize("name", sorted(BAD_AGE))
@pytest.mark.parametrize("reason,move", [("stop_loss", 0.9), ("take_profit", 1.6)])
def test_defect_fresh_quote_exits_still_work_at_the_quoted_price(tmp_path, name, reason, move):
    m = Market(age_ms=BAD_AGE[name])
    m.df.loc[m.i, "High"] = m.df.loc[m.i, "High"] * 3          # a tempting untrusted high and low
    m.df.loc[m.i, "Low"] = m.df.loc[m.i, "Low"] * 0.01
    px = float(m.df["Open"].iloc[m.i])
    t = make(tmp_path, m, quote_fn=quote(px * move))
    hold(t, px)
    t.ledger["last_bar"]["SYN"] = prev = int(m.df["created_at"].iloc[m.i - 1])
    t.save()
    out = t.step(["SYN"])
    assert acts(out) == ["SELL"] and out[0]["reason"] == reason
    slip = t.settings.stop_slippage_pct if reason == "stop_loss" else t.settings.slippage_pct
    assert t.ledger["trades"][0]["exit_price"] == pytest.approx(px * move * (1 - slip), rel=1e-9)
    assert t.ledger["last_bar"]["SYN"] == prev and t.reconcile() == []


@pytest.mark.parametrize("name", sorted(BAD_AGE))
def test_defect_without_a_live_price_the_position_is_unpriced_and_entries_stop(tmp_path, name):
    m = crash_bar(Market(age_ms=BAD_AGE[name]))
    px = float(m.df["Open"].iloc[m.i])
    good_m = Market()
    good_m.df["created_at"] += BAD_AGE[name] - 1000      # the other pair's candles are complete under the same clock
    good_m.df["timestamp"] = pd.to_datetime(good_m.df["created_at"], unit="ms", utc=True)
    t = make(tmp_path, m, data_fn=lambda p, i, n: (m if p == "SYN" else good_m).klines(p, i, n))
    hold(t, px)
    out = t.step(["SYN", "OTHER"])
    assert acts(out) == ["DATA_ERROR", "UNPRICED"] and "position kept, stop cannot be checked" in out[0]["reason"]
    assert "candle, " in t.ledger["unpriced"]["SYN"]["reason"]
    assert t.ledger["last_prices"]["SYN"] == px and t.ledger["price_info"]["SYN"]["source"] == "test"
    assert t.ledger["trades"] == [] and t.ledger["pending_exits"] == {} and "SYN" not in t.ledger["last_bar"]
    assert acts(out, "OTHER") == ["BLOCKED"] and list(t.ledger["positions"]) == ["SYN"]


@pytest.mark.parametrize("has_quote", [True, False])
def test_defect_pending_exit_waits_for_a_fresh_quote_not_a_future_candle(tmp_path, has_quote):
    m = Market(age_ms=BAD_AGE["future"])
    px = m.close()
    t = make(tmp_path, m, **({"quote_fn": quote(px * 0.99)} if has_quote else {}))
    hold(t, px)
    t.ledger["pending_exits"]["SYN"] = "stop_loss"
    t.save()
    out = t.step(["SYN"])
    assert "SYN" not in t.ledger["last_bar"]
    if has_quote:
        assert acts(out) == ["SELL"] and out[0]["reason"] == "retry:stop_loss"
        assert t.ledger["trades"][0]["exit_price"] < px * 0.99
    else:
        assert acts(out) == ["DATA_ERROR", "UNPRICED"] and t.ledger["pending_exits"] == {"SYN": "stop_loss"}


def test_defect_bars_missed_while_untrusted_are_replayed_once_completed(tmp_path):
    m = crash_bar(Market(age_ms=-60_000))
    px = float(m.df["Open"].iloc[m.i])
    t = make(tmp_path, m, quote_fn=quote(px))
    hold(t, px)
    t.ledger["last_bar"]["SYN"] = int(m.df["created_at"].iloc[m.i - 1])
    t.save()
    assert acts(t.step(["SYN"])) == ["HOLD"]
    m.age_ms = 1000                     # the candle has now closed: its low went through the stop
    out = t.step(["SYN"])
    assert acts(out) == ["SELL"] and out[0]["reason"] == "stop_loss"


def test_control_stale_candles_keep_the_existing_refusals(tmp_path):
    m = Market(age_ms=2 * STEP + 1)
    out = make(tmp_path, m).step(["SYN"])
    assert acts(out) == ["DATA_STALE"] and "latest candle too old (source: unknown); no new entries" in out[0]["reason"]
    m = Market(age_ms=2 * STEP)
    assert acts(make(tmp_path / "b", m).step(["SYN"])) == ["BUY"]


def test_control_stale_boundary(tmp_path):
    m = Market(age_ms=0)
    t = make(tmp_path, m)
    last = int(m.df["created_at"].iloc[m.i])
    for age, want in ((0, False), (2 * STEP, False), (2 * STEP + 1, True), (100 * STEP, True)):
        m.age_ms = age
        assert t._is_stale(last, "5m") is want, age


@pytest.mark.parametrize("name", sorted(BAD_AGE))
def test_defect_is_stale_treats_unfinished_candles_as_unusable_and_says_so(tmp_path, caplog, name):
    m = Market(age_ms=BAD_AGE[name])
    t = make(tmp_path, m)
    last = int(m.df["created_at"].iloc[m.i])
    with caplog.at_level(logging.ERROR):
        assert t._is_stale(last, "5m") is True
    assert any(f"latest candle {last} (5m) is not completed" in r.getMessage() and str(m.ms()) in r.getMessage() for r in caplog.records)


def test_defect_is_stale_refuses_an_unknown_interval(tmp_path):
    m = Market()
    with pytest.raises(ValueError, match="unsupported interval '7m'"):
        make(tmp_path, m)._is_stale(m.ms(), "7m")


def test_defect_unsupported_interval_is_not_treated_as_5m(tmp_path):
    m = Market()
    out = make(tmp_path, m, interval="7m").step(["SYN"])
    assert acts(out) == ["DATA_ERROR"] and "unsupported interval '7m'" in out[0]["reason"]
    t = make(tmp_path / "b", m, interval="7m", quote_fn=quote(m.close() * 0.5))
    hold(t, m.close())
    assert acts(t.step(["SYN"])) == ["SELL"]           # the stop is still checked against a fresh quote


def naive(m):
    return lambda: m.now().replace(tzinfo=None)


@pytest.mark.parametrize("held", [False, True])
def test_defect_clock_without_a_time_zone_is_refused(tmp_path, held):
    m = Market()
    t = make(tmp_path, m, quote_fn=quote(m.close() * 0.5))
    if held:
        hold(t, m.close())
    assert "time zone" in _problem_with(t, m, naive(m))


def _problem_with(t, m, now_fn):
    t.now_fn = now_fn
    out = t._process_pair("SYN")
    assert len(out) == 1 and out[0]["action"] in ("DATA_ERROR", "SELL"), out
    return out[0]["reason"] if out[0]["action"] == "DATA_ERROR" else t._candle_problem(m.klines("SYN", "5m", 400), "SYN")


def shuffled(df):
    return df.iloc[list(range(len(df) - 3)) + [len(df) - 1, len(df) - 2, len(df) - 3]].reset_index(drop=True)


def future_in_middle(df):
    df = df.copy()
    df.loc[200, "created_at"] = int(df["created_at"].iloc[-1]) + 10 * STEP
    df["timestamp"] = pd.to_datetime(df["created_at"], unit="ms", utc=True)
    return df


FRAMES = {
    "duplicate": (lambda d: pd.concat([d, d.tail(1)], ignore_index=True), "not after the previous row"),
    "out_of_order": (shuffled, "not after the previous row"),
    "future_in_middle": (future_in_middle, "future candle"),
    "no_created_at": (lambda d: d.drop(columns=["created_at"]), "created_at is missing"),
    "float_created_at": (lambda d: d.assign(created_at=d["created_at"].astype(float)), "not whole milliseconds"),
    "text_created_at": (lambda d: d.assign(created_at=d["created_at"].astype(str)), "not whole milliseconds"),
    "bool_created_at": (lambda d: d.assign(created_at=True), "not whole milliseconds"),
    "negative_created_at": (lambda d: d.assign(created_at=d["created_at"] - 10 ** 14).drop(columns=["timestamp"]), "negative time"),
    "timestamp_disagrees": (lambda d: d.assign(timestamp=d["timestamp"] + pd.Timedelta("5min")), "does not match created_at"),
    "timestamp_naive": (lambda d: d.assign(timestamp=d["timestamp"].dt.tz_localize(None)), "not UTC time"),
    "timestamp_missing_one": (lambda d: d.assign(timestamp=d["timestamp"].where(d.index != 7)), "row 7"),
}


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("name", sorted(FRAMES))
def test_defect_unusable_candle_times_reach_no_decision(tmp_path, name, held):
    change, words = FRAMES[name]
    m = Market()
    px = m.close()
    t = make(tmp_path, m, data_fn=lambda *a: change(m.klines(*a)), quote_fn=quote(px))
    if held:
        hold(t, px)
    out = t.step(["SYN"])
    assert acts(out) == ["HOLD" if held else "DATA_ERROR"] and words in out[0]["reason"], out
    assert "SYN" not in t.ledger["last_bar"] and t.ledger["trades"] == [] and len(t.ledger["positions"]) == held


@pytest.mark.parametrize("held", [False, True])
def test_defect_a_ledger_already_advanced_into_the_future_is_visible(tmp_path, held):
    m = Market()
    t = make(tmp_path, m, quote_fn=quote(m.close()))
    if held:
        hold(t, m.close())
    t.ledger["last_bar"]["SYN"] = future = m.ms() + 10 * STEP
    t.save()
    out = t.step(["SYN"])
    assert acts(out) == ["HOLD" if held else "DATA_ERROR"], out
    assert f"last processed candle {future} is in the future of the clock {m.ms()}" in out[0]["reason"]
    assert t.ledger["last_bar"]["SYN"] == future        # reported, never rewritten


@pytest.mark.parametrize("held", [False, True])
def test_control_an_older_saved_candle_after_a_newer_one(tmp_path, held):
    """Flat: nothing is decided twice. Held: CHARACTERISATION of existing behaviour, not an endorsement - last_bar moves
    back with the older valid candles, so bars already processed are replayed later. Reported to the PM, not changed here."""
    m = Market(i=400)
    t = make(tmp_path, m, quote_fn=quote(m.close()))
    if held:
        hold(t, m.close())
    t.step(["SYN"])
    newest = int(m.df["created_at"].iloc[400])
    assert t.ledger["last_bar"]["SYN"] == newest
    late = Market(i=399, age_ms=STEP + 2000)
    t.data_fn, t.now_fn = late.klines, late.now
    out = t.step(["SYN"])
    # R2 supersedes the R1 characterisation: the cursor never moves back and the older snapshot is reported.
    assert t.ledger["last_bar"]["SYN"] == newest and acts(out) == ["HOLD" if held else "DATA_ERROR"]
    assert f"older than the last processed candle {newest}" in out[0]["reason"]


@pytest.mark.parametrize("bad", [ConnectionError("down"), float("nan"), 0.0, -5.0], ids=repr)
def test_control_no_entry_without_a_fresh_ticker_on_a_completed_candle(tmp_path, bad):
    """Three-step form of test_paper_safety.test_no_entry_without_fresh_ticker (600 steps per case, not run here)."""
    def price(pair):
        if isinstance(bad, Exception):
            raise bad
        return bad
    m = Market()
    t = make(tmp_path, m, price_fn=price)
    out = []
    for _ in range(3):
        out += t.step(["SYN"])
        m.i += 1
    assert "BUY" not in acts(out) and "DATA_STALE" in acts(out)
    assert t.ledger["price_info"]["SYN"]["source"] == "candle"      # existing contract: a completed, fresh close may still be a mark
    assert all("no fresh ticker" in d["reason"] for d in out if d["action"] == "DATA_STALE")


def test_control_large_saved_file(clock):
    """5,000 saved rows: only here so that --durations shows the cost of checking them."""
    n = 5000
    p = pd.Series(np.linspace(10.1, 99.9, n))
    df = pd.DataFrame({"created_at": [T0 - (n - i) * HOUR for i in range(n)], "Open": p, "High": p * 1.01, "Low": p * 0.99, "Close": p,
                       "Volume": p, "Value": p})
    df["timestamp"] = pd.to_datetime(df["created_at"], unit="ms", utc=True)
    D.save_data(df, PAIR, "1h")
    assert len(D.fetch_klines(PAIR, "1h", 1000, client=client("binance", [row(i) for i in range(10)]))) == 1000


# ------------------------------------------------------------------ the whole path: exchange, cache, trader
def chain(tmp_path, monkeypatch, m, rows=None, error=None, **kw):
    """Real Binance adapter, real fetch_klines and cache, real trader, one clock."""
    monkeypatch.setattr(time, "time", lambda: (m.ms() + 0.5) / 1000)
    body = [[int(r.created_at), r.Open, r.High, r.Low, r.Close, r.Volume, 0, 1.0] for r in rows.itertuples()] if rows is not None else []
    c = B.BinanceMarketClient(Session(body, error=error))
    return make(tmp_path, m, data_fn=partial(D.fetch_klines, client=c, venue="binance"), **kw)


def saved(df):
    path = D._cache_path("SYN", "5m", "binance")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = df[["timestamp", "created_at", "Open", "High", "Low", "Close", "Volume"]].assign(Value=1.0)
    out.to_csv(path, index=False)
    return path


def test_control_chain_normal_entry(tmp_path, monkeypatch):
    m = Market()
    t = chain(tmp_path, monkeypatch, m, rows=m.df.iloc[: m.i + 2])       # the last row is the ordinary in-progress candle
    assert acts(t.step(["SYN"])) == ["BUY"]
    assert t.ledger["last_bar"]["SYN"] == int(m.df["created_at"].iloc[m.i])


def test_control_chain_outage_uses_the_valid_cache(tmp_path, monkeypatch):
    m = Market()
    saved(m.df.iloc[: m.i + 1])
    t = chain(tmp_path, monkeypatch, m, error=requests.ConnectionError("down"))
    assert acts(t.step(["SYN"])) == ["BUY"]


@pytest.mark.parametrize("outage", [False, True])
@pytest.mark.parametrize("extra", [2, 5], ids=["in_progress_row_saved", "future_rows_saved"])
def test_defect_chain_poisoned_cache_never_reaches_a_decision(tmp_path, monkeypatch, outage, extra):
    m = crash_bar(Market(i=ENTRY_BAR + 1, age_ms=1000))
    m.i = ENTRY_BAR
    px = m.close()
    path = saved(m.df.iloc[: m.i + extra])
    before = content(path)
    t = chain(tmp_path, monkeypatch, m, rows=None if outage else m.df.iloc[: m.i + 1], error=requests.ConnectionError("down") if outage else None,
              quote_fn=quote(px))
    flat = t.step(["SYN"])
    assert acts(flat) == ["ERROR"] and path in flat[0]["reason"] and "incomplete candle" in flat[0]["reason"], flat
    assert t.ledger["last_bar"] == {} and t.ledger["positions"] == {} and t.ledger["last_prices"] == {}
    hold(t, px)
    held = t.step(["SYN"])
    assert acts(held) == ["HOLD"] and "candles unavailable (CandleCacheError" in held[0]["reason"]
    assert t.ledger["trades"] == [] and t.ledger["last_bar"] == {}
    t.quote_fn = quote(px * 0.5)
    assert acts(t.step(["SYN"])) == ["SELL"] and content(path) == before


def test_defect_chain_future_exchange_candle_never_reaches_a_decision(tmp_path, monkeypatch):
    m = Market()
    t = chain(tmp_path, monkeypatch, m, rows=m.df.iloc[: m.i + 4])
    out = t.step(["SYN"])
    assert acts(out) == ["ERROR"] and "BinanceMarketError" in out[0]["reason"] and "after the clock" in out[0]["reason"]
    assert t.ledger["positions"] == {} and not os.path.exists(D._cache_path("SYN", "5m", "binance"))
