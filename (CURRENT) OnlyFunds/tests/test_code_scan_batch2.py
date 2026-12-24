"""Code-scan requests 33-45 (23 Dec 2026): order book, checksum reads, equity/price charts, candle gaps. Offline."""
import logging
import os

import numpy as np
import pandas as pd
import pytest

from core import binance_market_client as B
from core import bundle_manifest as M
from core.dashboard import equity_chart, price_chart
from core.data_quality import _open_times_ms, has_duplicates, missing_candles


# ------------------------------------------------------------------ Binance /depth (33, 38)
def quote(book):
    c = B.BinanceMarketClient()
    c._get = lambda path, params=None: book
    return c.get_quote("BTCUSDT")


def test_a_good_book_gives_bid_ask_and_size():
    q = quote({"bids": [["100", "2"]], "asks": [["101", "1.5"]]})
    assert (q.bid, q.ask, q.max_buy_qty) == (100.0, 101.0, 1.5)


@pytest.mark.parametrize("book", [
    {"bids": [["100", "0"]], "asks": [["101", "1"]]},          # no size at the bid
    {"bids": [["100", "-1"]], "asks": [["101", "1"]]},
    {"bids": [["100", "NaN"]], "asks": [["101", "1"]]},
    {"bids": [["100"]], "asks": [["101", "1"]]},               # size missing
    {"bids": ["99"], "asks": ["101"]},                         # strings, not [price, size]
    {"bids": [[True, "1"]], "asks": [["101", "1"]]},           # boolean price
    {"bids": [["100", "1"]], "asks": [[10 ** 400, "1"]]},      # too large for a float
    {"bids": [["101", "1"]], "asks": [["100", "1"]]},          # crossed
    {"bids": [], "asks": [["101", "1"]]},
    ["not", "a", "book"], None,
])
def test_a_bad_book_is_refused_with_the_market_named(book):
    with pytest.raises(B.BinanceMarketError, match="get_quote: /depth BTCUSDT"):
        quote(book)


# ------------------------------------------------------------------ checksum reads (37, 39)
def _bundle(tmp_path):
    from tests.test_bundle_manifest import make
    return make(tmp_path)


def _checksum_path(bundle):
    for root, _dirs, files in os.walk(bundle):
        for f in files:
            if f.endswith(".zip.CHECKSUM"):
                return os.path.join(root, f), os.path.relpath(os.path.join(root, f), bundle).replace(os.sep, "/")
    raise AssertionError("test bundle has no checksum file")


def _problems(bundle):
    from tests.test_bundle_manifest import build
    return build(bundle)["problems"]


def test_an_oversized_checksum_file_is_blamed_on_itself(tmp_path):
    bundle = _bundle(tmp_path)
    path, rel = _checksum_path(bundle)
    with open(path, "ab") as f:
        f.write(b" " * (M.MAX_CHECKSUM_BYTES + 1))
    hits = [p for p in _problems(bundle) if p.get("file") == rel]
    assert hits and hits[0]["code"] == "FILE_TOO_LARGE"
    assert not any(p.get("file") == rel[:-len(".CHECKSUM")] and p["code"] == "FILE_TOO_LARGE" for p in _problems(bundle))


def test_an_unreadable_checksum_file_is_not_called_too_large(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    path, rel = _checksum_path(bundle)
    real = M._read_regular

    def denied(p, limit):
        if os.path.abspath(p) == os.path.abspath(path):
            raise PermissionError(13, "Access is denied")
        return real(p, limit)
    monkeypatch.setattr(M, "_read_regular", denied)
    hits = [p for p in _problems(bundle) if p.get("file") == rel]
    assert hits and hits[0]["code"] == "UNREADABLE" and "PermissionError" in hits[0]["detail"]


# ------------------------------------------------------------------ equity chart (40, 41)
T = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")


def test_a_good_equity_frame_draws_equity_peak_and_drawdown():
    fig = equity_chart(pd.DataFrame({"time": T, "equity": [1.0, 2.0, 1.5], "drawdown_pct": [0, 0, -25.0]}))
    assert [t.name for t in fig.data] == ["equity", "peak", "drawdown %"]


@pytest.mark.parametrize("frame, needle", [
    ({"time": T, "equity": [1.0, np.nan, 3.0]}, "column 'equity'"),
    ({"time": T, "equity": [1.0, np.inf, 3.0]}, "rows [1]"),
    ({"time": T, "equity": [1.0, True, 3.0]}, "column 'equity'"),
    ({"time": T, "equity": [1.0, "x", 3.0]}, "column 'equity'"),
    ({"time": T, "equity": [1.0, 2.0, 3.0], "drawdown_pct": [0, np.nan, 0]}, "column 'drawdown_pct'"),
    ({"time": T, "value": [1.0, 2.0, 3.0]}, "'equity' is missing"),
])
def test_bad_equity_values_raise_naming_the_column(frame, needle):
    with pytest.raises(ValueError) as exc:
        equity_chart(pd.DataFrame(frame))
    assert needle in str(exc.value)


def test_a_datetime_index_still_works_without_a_time_column():
    assert len(equity_chart(pd.DataFrame({"equity": [1.0, 2.0, 3.0]}, index=T)).data) == 2


def test_an_empty_equity_frame_says_no_data_and_logs(caplog):
    with caplog.at_level(logging.WARNING):
        fig = equity_chart(pd.DataFrame(columns=["time", "equity", "drawdown_pct"]))
    assert [a.text for a in fig.layout.annotations] == ["No data"]
    assert "core.dashboard.equity_chart" in caplog.text


# ------------------------------------------------------------------ price chart trade times (42)
def _sig():
    n = 30
    close = np.linspace(100, 110, n)
    return pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
                         "Open": close, "High": close + 1, "Low": close - 1, "Close": close,
                         "ema_fast": close, "ema_slow": close, "bb_upper": close + 2, "bb_lower": close - 2,
                         "rsi": 50.0, "macd": 0.0, "macd_signal": 0.0, "macd_hist": 0.0,
                         "signal": 0.0, "confidence": 0.0})


def test_trade_times_in_mixed_iso_formats_are_drawn():
    trades = pd.DataFrame({"entry_time": ["2024-01-01T02:00:00Z", "2024-01-01T05:00:00.123+00:00"],
                           "exit_time": ["2024-01-01T03:00:00.5Z", "2024-01-01 06:00:00+00:00"],
                           "entry_price": [101.0, 102.0], "exit_price": [102.0, 101.0],
                           "exit_reason": ["tp", "sl"]})
    fig = price_chart(_sig(), "BTCUSDT", trades)
    buys = [t for t in fig.data if t.name == "buy"][0]
    assert len(buys.x) == 2


def test_an_unparseable_trade_time_raises_naming_the_chart_and_column():
    trades = pd.DataFrame({"entry_time": ["2024-01-01T02:00:00Z", "soon"], "exit_time": ["2024-01-01T03:00:00Z"] * 2,
                           "entry_price": [101.0, 102.0], "exit_price": [102.0, 101.0], "exit_reason": ["tp", "sl"]})
    with pytest.raises(ValueError, match="price_chart: 1 of 2 value\\(s\\) in column 'entry_time'"):
        price_chart(_sig(), "BTCUSDT", trades)


# ------------------------------------------------------------------ missing candles (43, 44, 45)
D = pd.DataFrame


def test_newest_first_candles_still_count_the_gap_and_last_n_takes_the_latest():
    assert missing_candles(D({"created_at": [180000, 60000]}), "1m") == 1
    assert missing_candles(D({"created_at": [240000, 120000, 60000]}), "1m", last_n=2) == 1


@pytest.mark.parametrize("ts", [
    pd.date_range("2024-01-01", periods=5, freq="min", tz="UTC").delete(2),
    pd.date_range("2024-01-01", periods=5, freq="min", tz="UTC").delete(2).astype("datetime64[ms, UTC]"),
    [str(x) for x in pd.date_range("2024-01-01", periods=5, freq="min", tz="UTC").delete(2)],
])
def test_timestamp_columns_of_any_unit_give_the_true_gap(ts):
    assert missing_candles(D({"timestamp": ts}), "1m") == 1


def test_complete_candles_have_no_gap_or_duplicates():
    df = D({"created_at": [0, 60000, 120000]})
    assert missing_candles(df, "1m") == 0 and not has_duplicates(df)
    assert missing_candles(D({"created_at": []}), "1m") == 0 and missing_candles(D({"close": []}), "1m") == 0


@pytest.mark.parametrize("call, needle", [
    (lambda: missing_candles(D({"timestamp": ["2024-01-01T00:00:00Z", None, "2024-01-01T00:02:00Z"]}), "1m"),
     "timestamp has 1 null"),
    (lambda: _open_times_ms(D({"created_at": [1704067200000, float("nan")]})), "created_at has 1 null"),
    (lambda: missing_candles(D({"created_at": [0, 60000]}), "invalid_interval"), "unknown interval"),
    (lambda: missing_candles(D({"close": [1.0, 2.0]}), "1m"), "no created_at or timestamp column"),
])
def test_bad_candle_input_is_logged_and_raised_never_zero(call, needle, caplog):
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError, match=needle):
        call()
    assert "core.data_quality" in caplog.text
