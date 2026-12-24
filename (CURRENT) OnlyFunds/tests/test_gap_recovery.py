"""DATA03: unresolved candle gaps stay exact, are reported, and only real held candles close them.

In-memory clients only; no thread, no network. Name prefixes:
  test_control_  passes on the baseline and the candidate
  test_defect_   fails on the baseline because of wrong behaviour (DATA-03 or its named failure cases)
  test_new_      fails on the baseline because the status/limit it reads does not exist there
"""
import json
import logging
import os

import pandas as pd
import pytest
import requests

from core import live_data as L

H = 3_600_000
NAN = float("nan")


def c(k, **kw):
    return {"created_at": k * H, "Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1.0, **kw}


def frame(*rows):
    return pd.DataFrame([c(r) if isinstance(r, int) else r for r in rows])


class Client:
    """Synthetic: ``klines`` returns the scripted candles; each ``klines_range`` call takes the next scripted answer."""

    def __init__(self, base, answers=()):
        self.base, self.answers, self.calls, self.stats = base, list(answers), [], {}

    def klines(self, symbol, interval, limit):
        base = self.base[symbol] if isinstance(self.base, dict) else self.base
        return frame(*base) if base else pd.DataFrame()

    def klines_range(self, symbol, interval, start, end):
        self.calls.append((symbol, start // H, end // H))
        assert len(self.calls) < 200, "unbounded paging"
        answer = self.answers.pop(0) if self.answers else pd.DataFrame()
        if callable(answer):
            answer = answer(start // H, end // H)
        if isinstance(answer, BaseException):
            raise answer
        return frame(*answer) if isinstance(answer, (list, tuple)) and answer else (
            pd.DataFrame() if isinstance(answer, (list, tuple)) else answer)


def market(base, answers=(), history=600, symbols=("SYN",)):
    client = Client(base, answers)
    return L.LiveMarket(list(symbols), "1h", client=client, history=history), client


def held(lm, s="SYN"):
    return [r["created_at"] // H for r in lm.buffers[s].rows]


def pending(lm, s="SYN"):
    return [(a // H, b // H) for a, b in lm.buffers[s].pending_gaps]


def serve(a, b):
    return list(range(a, b))


def said(caplog, *words):
    return any(all(str(w) in r.getMessage() for w in words) for r in caplog.records if r.levelno >= logging.WARNING)


# ------------------------------------------------------------------ imports / controls
def test_control_imports_resolve_to_the_stage():
    # INSTALL 14 Dec: the pack named its stage in OF2_STAGE; installed, live_data must be this app's own core module.
    app = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.normcase(os.path.abspath(L.__file__)) == os.path.normcase(os.path.join(app, "core", "live_data.py"))


def test_control_full_fill_then_repeat_refresh_changes_nothing():
    lm, cl = market([1, 5], [serve])
    out = lm.refresh_candles("SYN")
    assert list(out["created_at"] // H) == [1, 2, 3, 4, 5] and pending(lm) == [] and cl.calls == [("SYN", 2, 5)]
    assert lm.health["recovered_candles"] == 3 and lm.health["rest_backfills"] == 1
    accepted = lm.buffers["SYN"].stats["accepted"]
    for _ in range(3):
        assert list(lm.refresh_candles("SYN")["created_at"] // H) == [1, 2, 3, 4, 5]
    assert len(cl.calls) == 1 and lm.health["recovered_candles"] == 3
    assert lm.buffers["SYN"].stats["accepted"] == accepted == 5


def test_control_no_gap_makes_no_request():
    lm, cl = market([1, 2, 3])
    lm.refresh_candles("SYN")
    assert cl.calls == [] and pending(lm) == []


def test_control_failed_first_page_keeps_the_gap():
    lm, cl = market([1, 5], [L.FeedError("down"), serve])
    assert len(lm.refresh_candles("SYN")) == 2 and pending(lm) == [(2, 5)] and lm.health["backfill_failures"] == 1
    assert len(lm.refresh_candles("SYN")) == 5 and pending(lm) == []


def test_control_completed_klines_returns_tail_and_attrs():
    lm, _ = market([1, 5], [serve])
    out = lm.completed_klines("SYN", "1h", 2)
    assert list(out["created_at"] // H) == [4, 5] and out.attrs["source"] == "binance-live"
    with pytest.raises(ValueError):
        lm.completed_klines("SYN", "5m")


def test_control_unexpected_programming_error_is_not_swallowed_and_gap_stays():
    lm, _ = market([1, 5], [PermissionError("not allowlisted")])
    with pytest.raises(PermissionError):
        lm.refresh_candles("SYN")
    assert pending(lm) == [(2, 5)]


# ------------------------------------------------------------------ empty / partial
def test_defect_empty_response_stays_pending_and_is_requested_next_refresh():
    lm, cl = market([1, 5])
    assert len(lm.refresh_candles("SYN")) == 2
    assert pending(lm) == [(2, 5)] and lm.health.get("recovered_candles", 0) == 0
    lm.refresh_candles("SYN")
    assert cl.calls == [("SYN", 2, 5)] * 2 and pending(lm) == [(2, 5)]


def test_defect_empty_then_full_recovers_later():
    lm, cl = market([1, 5], [[], serve])
    lm.refresh_candles("SYN")
    assert list(lm.refresh_candles("SYN")["created_at"] // H) == [1, 2, 3, 4, 5]
    assert pending(lm) == [] and lm.health["recovered_candles"] == 3


def test_defect_partial_keeps_the_exact_rest_then_completes():
    lm, cl = market([1, 9], [[2, 3, 4], [], [5, 6, 7, 8]])
    lm.refresh_candles("SYN")
    assert pending(lm) == [(5, 9)] and lm.health["recovered_candles"] == 3 and held(lm) == [1, 2, 3, 4, 9]
    lm.refresh_candles("SYN")
    assert cl.calls == [("SYN", 2, 9), ("SYN", 5, 9), ("SYN", 5, 9)]
    assert pending(lm) == [] and lm.health["recovered_candles"] == 7 and held(lm) == list(range(1, 10))


def test_defect_middle_islands_out_of_order_keep_every_hole():
    lm, cl = market([0, 12], [[9, 3, 6]])
    lm.refresh_candles("SYN")
    assert pending(lm) == [(1, 3), (4, 6), (7, 9), (10, 12)] and held(lm) == [0, 3, 6, 9, 12]
    assert lm.health["recovered_candles"] == 3
    cl.answers = [serve] * 4
    lm.refresh_candles("SYN")
    assert cl.calls[-4:] == [("SYN", 1, 3), ("SYN", 4, 6), ("SYN", 7, 9), ("SYN", 10, 12)]
    assert pending(lm) == [] and held(lm) == list(range(13)) and lm.health["recovered_candles"] == 11
    n = len(cl.calls)
    lm.refresh_candles("SYN")
    assert len(cl.calls) == n and lm.health["recovered_candles"] == 11


def test_defect_several_gaps_one_empty_does_not_lose_another():
    lm, cl = market([1, 4, 7], [[], serve])
    lm.refresh_candles("SYN")
    assert pending(lm) == [(2, 4)] and held(lm) == [1, 4, 5, 6, 7]


# ------------------------------------------------------------------ duplicates / progress
def test_defect_rows_repeated_in_one_response_count_once():
    lm, _ = market([1, 4], [[2, 2, 2, 3]])
    lm.refresh_candles("SYN")
    assert pending(lm) == [] and held(lm) == [1, 2, 3, 4]
    assert lm.health["recovered_candles"] == 2


def test_defect_same_answer_every_time_stops_and_keeps_the_rest(caplog):
    lm, cl = market([1, 9], [[2]] * 150)
    lm.refresh_candles("SYN")
    assert len(cl.calls) == 2 and pending(lm) == [(3, 9)] and lm.health["recovered_candles"] == 1
    assert said(caplog, "SYN", "1h", "[10800000, 32400000)", "outside the requested range")


def test_defect_candles_filled_by_the_stream_during_the_request_are_not_recovered_by_rest():
    lm, cl = market([1, 4])

    def answer(a, b):
        lm.buffers["SYN"].add(c(2))                        # the stream delivers it while REST is answering
        return frame(2)
    cl.answers = [answer]
    lm.refresh_candles("SYN")
    assert held(lm) == [1, 2, 4] and pending(lm) == [(3, 4)] and lm.health["recovered_candles"] == 0


# ------------------------------------------------------------------ malformed rows
BAD = {"nan_close": (c(3, Close=NAN), "Close"), "inf_high": (c(3, High=float("inf")), "High"), "nan_open": (c(3, Open=NAN), "Open"),
       "nan_volume": (c(3, Volume=NAN), "Volume"), "inf_volume": (c(3, Volume=float("inf")), "Volume"),
       "negative_volume": (c(3, Volume=-1.0), "contradict"), "zero_price": (c(3, Low=0.0), "contradict"),
       "high_below_close": (c(3, High=100.2), "contradict"), "low_above_open": (c(3, Low=100.4), "contradict"),
       "missing_time": (c(3, created_at=None), "created_at"), "text_time": (c(3, created_at="soon"), "created_at"),
       "nan_time": (c(3, created_at=NAN), "created_at"), "half_millisecond": (c(3, created_at=3 * H + 0.5), "created_at"),
       "bool_time": (c(3, created_at=True), "created_at"), "off_grid": (c(3, created_at=3 * H + 5), "grid"),
       "text_price": (c(3, Close="dear"), "Close"), "none_price": (c(3, Open=None), "Open"),
       "before_range": (c(0), "outside"), "after_range": (c(40), "outside"), "range_end": (c(6), "outside"),
       "other_symbol": (c(3, symbol="OTHER"), "symbol"), "other_interval": (c(3, interval="5m"), "interval"),
       "no_trades": (c(3, Trades=None), "Trades"), "nan_quote_volume": (c(3, QuoteVolume=NAN), "QuoteVolume")}


@pytest.mark.parametrize("name", sorted(BAD))
def test_defect_bad_row_is_reported_and_never_closes_the_gap(name, caplog):
    bad, words = BAD[name]
    extra = {k: v for k, v in (("symbol", "SYN"), ("interval", "1h"), ("Trades", 5), ("QuoteVolume", 5.0)) if k in bad}
    lm, cl = market([1, 6], [[c(2, **extra), bad, c(5, **extra)]])
    out = lm.refresh_candles("SYN")
    assert list(out["created_at"] // H) == [1, 2, 5, 6] and pending(lm) == [(3, 5)]
    assert lm.health["recovered_candles"] == 2 and lm.health["backfill_rejected_rows"] == 1
    assert said(caplog, "SYN", "1h", "[7200000, 21600000)", "row 1 rejected", words)
    cl.answers = [serve]
    lm.refresh_candles("SYN")
    assert cl.calls[-1] == ("SYN", 3, 5) and pending(lm) == [] and held(lm) == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("answer,words", [(lambda a, b: None, "NoneType"), (lambda a, b: {"code": -1}, "dict"),
                                          (lambda a, b: pd.DataFrame({"x": [1]}), "created_at")])
def test_defect_unusable_response_is_reported_and_gap_stays(answer, words, caplog):
    lm, _ = market([1, 5], [answer])
    assert len(lm.refresh_candles("SYN")) == 2 and pending(lm) == [(2, 5)]
    assert said(caplog, "SYN", "1h", words)


def test_defect_all_rows_bad_stops_after_one_request(caplog):
    lm, cl = market([1, 5], [lambda a, b: frame(c(2, Close=NAN), c(3, High=1.0))] * 100)
    lm.refresh_candles("SYN")
    assert len(cl.calls) == 1 and pending(lm) == [(2, 5)] and held(lm) == [1, 5]
    assert said(caplog, "returned 2 rows and no usable candle")


def test_defect_nonfinite_candle_from_the_normal_refresh_cannot_close_a_gap():
    lm, cl = market([1, 5], [L.FeedError("down")])
    lm.refresh_candles("SYN")
    cl.base = [1, c(3, Close=NAN), 5]
    lm.refresh_candles("SYN")
    assert pending(lm) == [(2, 5)] and held(lm) == [1, 5] and lm.buffers["SYN"].stats["rejected"] == 1


def test_control_valid_candle_from_the_normal_refresh_is_kept():
    lm, cl = market([1, 5], [L.FeedError("down"), serve, serve])
    lm.refresh_candles("SYN")
    cl.base = [1, 3, 5]
    lm.refresh_candles("SYN")
    assert held(lm) == [1, 2, 3, 4, 5] and pending(lm) == []


# ------------------------------------------------------------------ errors
@pytest.mark.parametrize("exc", [TimeoutError("slow"), requests.Timeout("slow"), ConnectionError("reset")])
def test_defect_timeout_on_the_first_page_keeps_rows_and_gap(exc, caplog):
    lm, _ = market([1, 5], [exc])
    assert len(lm.refresh_candles("SYN")) == 2 and pending(lm) == [(2, 5)] and lm.health["backfill_failures"] == 1
    assert said(caplog, "SYN", "1h", "[7200000, 18000000)", type(exc).__name__)


@pytest.mark.parametrize("exc", [L.FeedError("down"), TimeoutError("slow"), requests.ConnectionError("reset")])
def test_defect_failure_on_a_later_page_keeps_progress_and_the_exact_rest(exc):
    lm, cl = market([1, 9, 12], [[2, 3], exc, serve, serve])
    assert list(lm.refresh_candles("SYN")["created_at"] // H) == [1, 2, 3, 9, 12]
    assert pending(lm) == [(4, 9), (10, 12)] and lm.health["recovered_candles"] == 2 and len(cl.calls) == 2
    lm.refresh_candles("SYN")
    assert cl.calls[2:] == [("SYN", 4, 9), ("SYN", 10, 12)] and pending(lm) == [] and held(lm) == list(range(1, 13))


def test_new_unexpected_error_still_leaves_exact_gaps_and_counts():
    lm, _ = market([1, 9], [[2, 3], RuntimeError("bug")])
    with pytest.raises(RuntimeError):
        lm.refresh_candles("SYN")
    assert pending(lm) == [(4, 9)] and lm.health["recovered_candles"] == 2 and lm.health["backfill_incomplete"] == 1


# ------------------------------------------------------------------ other gaps
def test_defect_gap_added_during_the_request_is_not_closed_by_that_response():
    lm, cl = market([1, 5])

    def answer(a, b):
        lm.buffers["SYN"].add(c(9))                        # a new distinct gap [6, 9) appears meanwhile
        return frame(2, 3, 4, 6, 7, 8)                     # rows of the new gap were not requested here
    cl.answers = [answer]
    lm.refresh_candles("SYN")
    assert held(lm) == [1, 2, 3, 4, 5, 9] and pending(lm) == [(6, 9)]
    cl.answers = [serve]
    lm.refresh_candles("SYN")
    assert pending(lm) == [] and held(lm) == list(range(1, 10))


def test_defect_one_gaps_response_does_not_close_another_pending_gap():
    lm, _ = market([1, 3, 5], [lambda a, b: frame(2, 4), []])
    lm.refresh_candles("SYN")
    assert held(lm) == [1, 2, 3, 5] and pending(lm) == [(4, 5)]


def test_defect_symbols_are_independent():
    lm, cl = market({"AAA": [1, 4], "BBB": [1, 4]}, [[], serve], symbols=("AAA", "BBB"))
    lm.refresh_candles("AAA")
    lm.refresh_candles("BBB")
    assert pending(lm, "AAA") == [(2, 4)] and pending(lm, "BBB") == [] and held(lm, "AAA") == [1, 4]


def test_defect_pending_gap_on_an_empty_buffer_is_kept_exactly():
    lm, cl = market([], [[4, 2]])
    lm.buffers["SYN"].pending_gaps.append((2 * H, 6 * H))
    lm.refresh_candles("SYN")
    assert pending(lm) == [(3, 4), (5, 6)] and held(lm) == [2, 4] and lm.health["recovered_candles"] == 2


# ------------------------------------------------------------------ retention / limits
def small(base, answers, maxlen):
    lm, cl = market(base, answers)
    lm.buffers["SYN"].maxlen = maxlen
    return lm, cl


def test_defect_rows_trimmed_away_are_not_recovery(caplog):
    lm, cl = small([0, 1, 20], [lambda a, b: list(range(a, min(b, a + 6)))] * 20, maxlen=10)
    lm.refresh_candles("SYN")
    assert held(lm) == list(range(11, 21)) and lm.health["recovered_candles"] == 9
    assert said(caplog, "SYN", "10-candle buffer", "not counted as recovered")


def test_new_gap_larger_than_the_buffer_is_exposed_exactly_and_not_requested_again():
    lm, cl = small([0, 1, 20], [serve] * 5, maxlen=10)
    lm.refresh_candles("SYN")
    assert pending(lm) == [] and lm.buffers["SYN"].retention_gaps == [(2 * H, 11 * H)]
    n, h = len(cl.calls), lm.feed_health()
    assert h["gap_status"] == "retention_limited" and h["retention_missing_candles"] == 9 and h["open_missing_candles"] == 0
    assert h["incomplete_gaps"]["SYN"]["buffer_capacity"] == 10 and "cannot be recovered" in h["incomplete_gaps"]["SYN"]["problem"]
    cl.base = [20]
    lm.refresh_candles("SYN")
    assert len(cl.calls) == n and lm.health["recovered_candles"] == 9
    assert lm.buffers["SYN"].retention_gaps == [(2 * H, 11 * H)]


def test_new_permanently_empty_gap_ages_out_and_stops_being_requested():
    lm, cl = small([1, 4], [], maxlen=5)
    lm.refresh_candles("SYN")
    for k in range(5, 10):
        lm.buffers["SYN"].add(c(k))
    cl.base = [9]
    lm.refresh_candles("SYN")
    assert len(cl.calls) == 1 and pending(lm) == [] and lm.buffers["SYN"].retention_gaps == [(2 * H, 4 * H)]


def test_new_recovered_rows_evicted_by_a_later_gap_in_the_same_refresh_are_not_counted():
    lm, cl = small([0, 3, 12], [serve, serve], maxlen=8)
    lm.refresh_candles("SYN")
    assert held(lm) == list(range(5, 13)) and lm.health["recovered_candles"] == 7
    assert lm.buffers["SYN"].retention_gaps == [(1 * H, 3 * H), (4 * H, 5 * H)] and pending(lm) == []


def test_new_request_limit_is_visible_bounded_and_resumes(caplog):
    lm, cl = market(list(range(0, 122, 2)))                 # 60 separate one-candle holes
    lm.refresh_candles("SYN")
    assert len(cl.calls) == L.MAX_BACKFILL_REQUESTS == 50 and len(pending(lm)) == 60
    assert said(caplog, "request limit 50")
    lm.refresh_candles("SYN")
    assert cl.calls[50] == ("SYN", 101, 102) and len(cl.calls) == 100 and len(set(cl.calls)) == 60


# ------------------------------------------------------------------ status
def test_new_health_separates_cumulative_from_outstanding_and_survives_json(tmp_path):
    lm, cl = market([1, 6], [[2], []])
    lm.refresh_candles("SYN")
    h = json.loads(json.dumps(lm.feed_health(), allow_nan=False))
    assert h["gap_status"] == "incomplete" and h["open_missing_candles"] == 3 and h["recovered_candles"] == 1
    assert h["incomplete_gaps"]["SYN"]["open_gaps"] == [[3 * H, 6 * H]] and "no usable candle" in h["incomplete_gaps"]["SYN"]["problem"]
    assert h["buffers"]["SYN"]["missing_candles"] == 4 and h["backfill_incomplete"] == 1
    cl.answers = [serve]
    lm.refresh_candles("SYN")
    h = lm.feed_health()
    assert h["gap_status"] == "complete" and h["incomplete_gaps"] == {} and h["open_missing_candles"] == 0
    assert h["buffers"]["SYN"]["missing_candles"] == 4 and h["recovered_candles"] == 4 and h["backfill_incomplete"] == 1


def test_new_health_is_current_when_the_stream_fills_the_gap_between_refreshes():
    lm, _ = market([1, 4])
    lm.refresh_candles("SYN")
    for k in (2, 3):
        lm.buffers["SYN"].add(c(k))
    assert lm.feed_health()["gap_status"] == "complete"


def test_control_forward_report_reads_the_health_file(tmp_path):
    from core.forward_reports import market_section
    lm, cl = market([1, 6], [serve])
    rows = []
    for minute in (1, 2):
        rows.append(dict(lm.feed_health(), time="2026-01-01T00:0%d:00+00:00" % minute, recovered_candles=lm.health.get("recovered_candles", 0)))
        lm.refresh_candles("SYN")
    (tmp_path / "feed_health").mkdir()
    (tmp_path / "feed_health" / "2026-01-01.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = market_section(str(tmp_path), pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-01-02", tz="UTC"), 60)
    assert out["recovered_candles"] == 4 and out["rest_backfill_requests"] == 1


# ------------------------------------------------------------------ the real REST client (fake HTTP session)
class Resp:
    status_code, headers, text = 200, {}, ""

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


def rest(payloads):
    class Session:
        calls = []

        def get(self, url, params=None, timeout=None):
            self.calls.append(params)
            return Resp(payloads.pop(0))
    cl = L.BinancePublicClient(session=Session(), sleep=lambda s: None, min_interval=0)
    cl._synced_at = L.time.monotonic()
    return cl


def raw(k, **kw):
    r = [k * H, "100", "101", "99", "100.5", "1", k * H + H - 1, "100", 5, "0", "0", "0"]
    for i, v in kw.items():
        r[int(i[1:])] = v
    return r


def rest_market(answers):
    cl = rest([[raw(1), raw(6)]] + answers)
    return L.LiveMarket(["SYN"], "1h", client=cl, history=50), cl


@pytest.mark.parametrize("name,bad,words", [("null_time", raw(3, _0=None), "open time"), ("text_time", raw(3, _0="x"), "open time"),
                                            ("huge_time", raw(3, _0=10 ** 30), "open time"), ("short", [3 * H, "1"], "open time"),
                                            ("not_a_list", None, "open time"), ("text_price", raw(3, _4="dear"), "Close"),
                                            ("null_trades", raw(3, _8=None), "Trades")])
def test_defect_real_client_reports_one_bad_row_and_keeps_the_rest(name, bad, words, caplog):
    lm, cl = rest_market([[raw(2), bad, raw(5)]])
    assert list(lm.refresh_candles("SYN")["created_at"] // H) == [1, 2, 5, 6] and pending(lm) == [(3, 5)]
    assert lm.health["backfill_rejected_rows"] == 1 and said(caplog, "SYN", "1h", "row 1 rejected", words)


@pytest.mark.parametrize("payload", [None, {}, {"code": -1, "msg": "x"}, "text"])
def test_defect_real_client_null_or_wrong_payload_is_a_visible_failure(payload, caplog):
    lm, cl = rest_market([payload])
    assert len(lm.refresh_candles("SYN")) == 2 and pending(lm) == [(2, 6)] and lm.health["backfill_failures"] == 1
    assert said(caplog, "SYN", "1h", "expected a list of candles")


def test_defect_real_client_unreadable_column_is_a_visible_failure(caplog):
    lm, cl = rest_market([[raw(2), raw(3, _8=5.5)]])
    assert len(lm.refresh_candles("SYN")) == 2 and pending(lm) == [(2, 6)] and lm.health["backfill_failures"] == 1
    assert said(caplog, "could not be read")


def test_control_real_client_full_fill():
    lm, cl = rest_market([[raw(k) for k in (2, 3, 4, 5)]])
    assert list(lm.refresh_candles("SYN")["created_at"] // H) == [1, 2, 3, 4, 5, 6]
    assert cl.session.calls[1]["startTime"] == 2 * H and cl.session.calls[1]["endTime"] == 6 * H - 1


def test_control_stream_candles_unchanged():
    lm, _ = market([1])
    lm.refresh_candles("SYN")
    lm._on_ws("kline", {**c(2), "symbol": "SYN"})
    lm._on_ws("kline", {**c(2), "symbol": "SYN"})
    lm._on_ws("kline", {**c(4), "symbol": "SYN"})
    b = lm.buffers["SYN"]
    assert held(lm) == [1, 2, 4] and b.stats["duplicates"] == 1 and b.stats["gaps"] == 1 and pending(lm) == [(3, 4)]
