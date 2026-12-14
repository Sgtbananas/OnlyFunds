"""Clock merge of 14 Dec 2026: the exchange-clock safety rework (OF2_CLOCK_SAFETY_R2) combined with the sync-failure
reporting added on 13 Dec (retry wait, failure count, clock source). Offline: fake HTTP session and fake clocks only."""
import email.utils
import logging

import pytest

from core import live_data as L
from tests.test_live_data import H, Resp, Session, _Mono


def _fresh(monkeypatch, responses, mono_t=100_000.0):
    """A client that has never synchronized, on a controllable monotonic clock and a fixed local clock (2 h)."""
    c = L.BinancePublicClient(session=Session(responses), sleep=lambda s: None, min_interval=0, max_retries=1)
    mono = _Mono(mono_t)
    monkeypatch.setattr(L, "time", mono)
    monkeypatch.setattr(L, "utc_now_ms", lambda: 2 * H)
    return c, mono


def _clock_lines(caplog):
    return [r for r in caplog.records if r.name == L.logger.name and "now_ms" in r.getMessage()]


def test_http_error_body_never_reaches_the_failure_text_or_the_log(monkeypatch, caplog):
    bad = Resp({"code": -1}, status=403)
    bad.text = "<html>denied apiKey=SECRET123</html>"
    c, _ = _fresh(monkeypatch, [bad])
    with caplog.at_level(logging.DEBUG, logger=L.logger.name):
        c.now_ms()
    assert "HTTP 403" in c.last_time_sync_error and "SECRET" not in c.last_time_sync_error
    assert not [r for r in caplog.records if "SECRET" in r.getMessage()]
    assert "SECRET" not in str(c.clock_status())


def test_candles_stay_refused_during_the_retry_wait_then_recover(monkeypatch):
    c, mono = _fresh(monkeypatch, [L.requests.ConnectionError("down"), Resp({"serverTime": 3 * H})])
    c.now_ms()
    for _ in range(3):                                   # inside the wait: no new request, still not verified
        mono.t += 10
        c.now_ms()
        assert c.clock_status()["verified"] is False
        with pytest.raises(L.ClockUnverifiedError, match="not verified"):
            c._verified_now("test")
    assert len(c.session.calls) == 1
    mono.t += L.SYNC_FAILURE_RETRY_S
    assert c.now_ms() == 3 * H and c.clock_status()["verified"] is True
    assert c.clock_source == "exchange-synced" and len(c.session.calls) == 2


def test_one_warning_per_failure_streak(monkeypatch, caplog):
    down = L.requests.ConnectionError("down")
    c, mono = _fresh(monkeypatch, [down, down, down, Resp({"serverTime": 3 * H}), down])
    with caplog.at_level(logging.DEBUG, logger=L.logger.name):
        for _ in range(3):
            c.now_ms()
            mono.t += L.SYNC_FAILURE_RETRY_S
        failed_lines = [r for r in _clock_lines(caplog) if "sync failed" in r.getMessage()]
        assert len(failed_lines) == 1 and failed_lines[0].levelno == logging.WARNING
        assert c.stats["time_sync_failures"] == 3 and c.clock_status()["failures_since_sync"] == 3
        c.now_ms()                                       # recovers
        assert c.clock_source == "exchange-synced"
        mono.t += 3601                                   # due again, fails: a new streak warns once more
        c.now_ms()
    failed_lines = [r for r in _clock_lines(caplog) if "sync failed" in r.getMessage()]
    assert len(failed_lines) == 2 and c.clock_source == "stale-offset"


def test_a_date_header_from_an_earlier_answer_is_never_compared(monkeypatch):
    c, _ = _fresh(monkeypatch, [])
    # an earlier answer on this thread carried a Date an hour away from the exchange time read next
    c._clock_read.http_date = email.utils.formatdate((3 * H - H) / 1000, usegmt=True)
    monkeypatch.setattr(c, "server_time_ms", lambda: 3 * H)    # an answer that sets no header of its own
    assert c.sync_time() == H
    status = c.clock_status()
    assert status["verified"] is True and status["http_date_diff_ms"] is None


def test_a_date_header_of_the_same_answer_is_still_checked(monkeypatch):
    far = email.utils.formatdate((3 * H + 60_000) / 1000, usegmt=True)       # 60 s from serverTime
    c, _ = _fresh(monkeypatch, [Resp({"serverTime": 3 * H}, headers={"Date": far})])
    with pytest.raises(L.ClockError, match="Date header"):
        c.sync_time()
    assert c.clock_status()["verified"] is False


def test_a_slow_failed_sync_still_waits_the_full_retry_period(monkeypatch):
    """Review 14 Dec: the wait is timed from the end of the failed sync, so a sync that slept (429 Retry-After) is not
    retried on the very next read."""
    c, mono = _fresh(monkeypatch, [Resp({"serverTime": 3 * H})])

    def slow_failure():
        mono.t += L.SYNC_FAILURE_RETRY_S + 5            # the request took longer than the retry period, then failed
        raise L.FeedError("network error on /api/v3/time: ReadTimeout")
    monkeypatch.setattr(c, "server_time_ms", slow_failure)
    c.now_ms()
    assert c.stats["time_sync_failures"] == 1
    mono.t += 1
    c.now_ms()                                           # one second after the failure: no new attempt
    assert c.stats["time_sync_failures"] == 1 and c.clock_status()["verified"] is False
