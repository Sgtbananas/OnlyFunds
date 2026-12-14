"""R2: the unsafe clock cases of R1 are closed. Real client, market, engine, trader, session and market-pulse code; only the
session (fake exchange) and the clocks are fake. Every ``test_fix_`` fails on the R1 code; ``test_keep_`` passes on both.

conftest lets old tests hand-set ``_synced_at``; clients here never do that, except where a test sets ``strict_clock``."""
import email.utils
import json
import logging
import os
import sys
import threading
from datetime import datetime, timedelta, timezone

import pytest
import requests

from core import forward_reports as FR
from core import live_data as L
from core import monitoring as M
from core import session as S
from core.forward import ForwardPaperEngine
from core.paper_trader import PaperTrader
from core.selection import StrategySelector
from tests.clock_provenance_helpers import DOWN, H, SECRET, T0, Clocks, Session, exchange, make, rows_to, server, warnings  # noqa: F401  (INSTALL 14 Dec)
from tests.test_forward import settings
from tests.test_gap_recovery import frame, raw

LAST = 490_000 * H - H          # newest closed candle at T0
FORMING = 490_000 * H


def unverified(fn, *words):
    with pytest.raises(L.FeedError) as e:
        fn()
    assert type(e.value).__name__ == "ClockUnverifiedError", e.value
    for w in ("exchange clock not verified",) + words:
        assert w in str(e.value), (w, str(e.value))


def engine(tmp_path, clk, cl):
    lm = L.LiveMarket(["SYN"], "1h", client=cl)
    cfg = settings()
    cfg.interval = "1h"
    now = lambda: datetime.fromtimestamp(clk.wall / 1000, timezone.utc)           # noqa: E731
    return lm, ForwardPaperEngine(["SYN"], cfg, str(tmp_path), lm, selector=StrategySelector([]), now_fn=now), now


# ------------------------------------------------------------------ 1. the first hour after a start
@pytest.mark.parametrize("uptime", [0.5, 5.0, 600.0, 3599.0, 3600.0])
def test_fix_first_read_asks_the_exchange_whatever_the_uptime(make, uptime):
    cl, clk = server(make, 11 * H, mono=uptime)                   # this computer's clock is 11 h slow, as on 24 Nov
    assert cl.now_ms() == T0 + 11 * H and cl.session.times() == 1 and cl.clock_status()["verified"]


def test_fix_failed_first_hour_is_refused_then_recovers(make):
    holder = []
    cl, clk = make([DOWN] * 3 + [exchange(holder, 11 * H)], rows_to(LAST + 11 * H), mono=600.0)
    holder.append(clk)
    unverified(lambda: cl.klines("SYN", "1h"), "never_synchronized", "sync_failed")
    unverified(lambda: cl.klines("SYN", "1h"), "never_synchronized", "sync_failed")   # MERGE 14 Dec: retry waits
    clk.advance(L.SYNC_FAILURE_RETRY_S)
    assert int(cl.klines("SYN", "1h")["created_at"].iloc[-1]) == LAST + 11 * H


def test_keep_hourly_interval_and_request_count_while_verified(make):
    cl, clk = server(make, 5)
    for _ in range(100):
        cl.now_ms()
        clk.advance(36)
    assert cl.session.times() == 1
    clk.advance(1)
    cl.now_ms()
    assert cl.session.times() == 2


# ------------------------------------------------------------------ 2. forming candles
@pytest.mark.parametrize("wall", [T0 + H, T0 - H, T0, T0 + 11 * H])
def test_fix_no_verified_clock_no_candles(make, wall):
    cl, clk = make([DOWN], rows_to(FORMING), wall=wall)
    lm = L.LiveMarket(["SYN"], "1h", client=cl)
    unverified(lambda: lm.completed_klines("SYN"), "never_synchronized")
    unverified(lambda: cl.klines("SYN", "1h"), "never_synchronized")
    assert len(lm.buffers["SYN"].rows) == 0


@pytest.mark.parametrize("step", [H, -H, 11 * H, 1500, -1500])
def test_fix_local_clock_step_is_noticed_and_resynchronized(make, step):
    cl, clk = server(make, 0, rows=rows_to(FORMING))
    cl.now_ms()
    clk.step(step)
    cl.session.answers = [{"serverTime": T0}]                     # the exchange did not move
    df = cl.klines("SYN", "1h")
    assert int(df["created_at"].iloc[-1]) == LAST and df.attrs["clock"]["verified"] and cl.session.times() == 2


def test_fix_local_clock_step_with_exchange_time_down_is_refused(make):
    cl, clk = server(make, 0, rows=rows_to(FORMING))
    lm = L.LiveMarket(["SYN"], "1h", client=cl)
    assert int(lm.completed_klines("SYN")["created_at"].iloc[-1]) == LAST
    cl.session.answers = [DOWN]
    clk.step(H)
    unverified(lambda: lm.completed_klines("SYN"), "local_clock_moved")
    assert lm.buffers["SYN"].rows[-1]["created_at"] == LAST      # the forming candle never entered


def test_fix_overdue_refresh_failure_is_refused_then_recovers(make):
    cl, clk = server(make, 0, rows=rows_to(LAST))
    good = cl.session.answers
    cl.now_ms()
    cl.session.answers = [DOWN]
    clk.advance(3601)
    unverified(lambda: cl.klines("SYN", "1h"), "last_verified_offset", "sync_overdue")
    cl.session.answers = good
    unverified(lambda: cl.klines("SYN", "1h"), "last_verified_offset", "sync_overdue")   # MERGE 14 Dec: retry waits
    clk.advance(L.SYNC_FAILURE_RETRY_S)
    assert cl.klines("SYN", "1h").attrs["clock"]["verified"]


def test_fix_slow_sync_is_refused_until_a_quick_one(make):
    cl, clk = server(make, 0, rows=rows_to(LAST))
    cl.session.delay = 8.0
    unverified(lambda: cl.klines("SYN", "1h"), "sync_too_slow")
    cl.session.delay = 0.1
    assert cl.klines("SYN", "1h").attrs["clock"]["bound_ms"] in (50, 51)


def test_fix_hand_set_fields_are_no_evidence(make):
    cl, clk = make([DOWN], rows_to(LAST))
    cl.strict_clock, cl._synced_at = True, clk.mono
    unverified(lambda: cl.klines("SYN", "1h"), "sync_time_set_without_a_sync")
    good, clk = server(make, 0, rows=rows_to(LAST))
    good.now_ms()
    good.time_offset_ms = H                                       # edited offset: synchronized again, not used
    assert good.now_ms() == clk.wall and good.session.times() == 2


def test_fix_replaced_clock_is_no_evidence(make):
    cl, clk = server(make, 0, rows=rows_to(LAST))
    cl.now_ms = lambda: T0
    unverified(lambda: cl.klines("SYN", "1h"), "clock_value_not_from_this_client")


def test_fix_replaced_clock_after_a_good_read_is_no_evidence(make):
    cl, clk = server(make, 0, rows=rows_to(LAST))
    assert len(cl.klines("SYN", "1h")) == 70                      # leaves a verified status for this thread
    cl.now_ms = lambda: T0 + 7
    unverified(lambda: cl.klines("SYN", "1h"), "clock_value_not_from_this_client")


def test_fix_http_error_body_reaches_neither_status_nor_log_nor_refusal(make, caplog):
    caplog.set_level(logging.DEBUG)
    cl, clk = make([(403, "<html>" + SECRET + "</html>")], rows_to(LAST))
    with pytest.raises(L.ClockUnverifiedError) as e:
        cl.klines("SYN", "1h")
    text = str(e.value) + json.dumps(L.LiveMarket(["SYN"], "1h", client=cl).feed_health()) + caplog.text
    assert "HTTP 403" in text and "SECRET" not in text


def test_keep_caller_supplied_clock_is_served_but_never_verified(make):
    cl, clk = make([DOWN], rows_to(LAST))
    df = cl.klines("SYN", "1h", now_ms=T0)
    assert len(df) == 70 and not df.attrs["clock"]["verified"] and cl.session.times() == 0


# ------------------------------------------------------------------ 3. backfill
def test_fix_backfill_refuses_an_unverified_clock(make):
    cl, clk = make([DOWN], [raw(490_000)], wall=T0 + H)
    unverified(lambda: cl.klines_range("SYN", "1h", FORMING, FORMING + H), "klines_range", "never_synchronized")


def test_fix_backfill_carries_the_clock_status(make):
    cl, clk = server(make, 0, rows=[raw(489_000)])
    assert cl.klines_range("SYN", "1h", 489_000 * H, 489_001 * H).attrs["clock"]["verified"]


def test_fix_clock_loss_between_klines_and_backfill_keeps_the_gap_pending(make, caplog):
    rows = rows_to(LAST, 10)
    del rows[4]
    cl, clk = server(make, 0, rows=rows)
    lm = L.LiveMarket(["SYN"], "1h", client=cl)
    real = cl.klines

    def klines(*a, **k):
        df = real(*a, **k)
        cl.session.answers = [DOWN]                               # the clock goes bad right after this response
        clk.step(H)
        return df
    cl.klines = klines
    df = lm.completed_klines("SYN")
    h = lm.feed_health()
    assert len(df) == 9 and h["gap_status"] == "incomplete" and h["backfill_failures"] == 1
    assert "ClockUnverifiedError" in h["incomplete_gaps"]["SYN"]["problem"]


@pytest.mark.parametrize("answer", [None, [], 5, {}, {"serverTime": None}, {"serverTime": "abc"}, {"serverTime": True}])
def test_fix_malformed_clock_is_a_named_feed_error_everywhere(make, answer):
    cl, clk = make([answer], [raw(489_000)])
    for call in (lambda: cl.klines("SYN", "1h"), lambda: cl.klines_range("SYN", "1h", 489_000 * H, 489_001 * H)):
        unverified(call, "sync_failed")
    with pytest.raises(L.ClockError, match="server_time_ms"):
        cl.sync_time()
    f = cl.clock_status()["last_failure"]
    assert f["type"] == "ClockError" and len(f["detail"]) <= 200


@pytest.mark.parametrize("value", [True, False, 0, -5, 1.5, 2 ** 43, 10 ** 30, "9" * 5000, "", "1.5"])
def test_fix_impossible_times_leave_the_offset_and_are_refused(make, value):
    cl, clk = server(make, 5000, rows=rows_to(LAST))
    cl.now_ms()
    cl.session.answers = [{"serverTime": value}]
    clk.advance(3601)
    unverified(lambda: cl.klines("SYN", "1h"), "last_verified_offset")
    assert cl.time_offset_ms == 5000 and cl.clock_status()["last_failure"]["type"] == "ClockError"


# ------------------------------------------------------------------ a believable but wrong exchange time
@pytest.mark.parametrize("value", [T0 // 1000, T0 * 1000 % 2 ** 43, 123, T0 + 367 * 24 * H, T0 - 367 * 24 * H])
def test_fix_wrong_unit_or_far_away_time_is_refused(make, value):
    cl, clk = make([{"serverTime": value}], rows_to(LAST))
    unverified(lambda: cl.klines("SYN", "1h"), "sync_failed")
    assert cl.time_offset_ms == 0


def dated(cl, text):
    real = cl.session.get

    def get(*a, **k):
        r = real(*a, **k)
        r.headers["Date"] = text
        return r
    cl.session.get = get


def stamp(ms):
    return email.utils.formatdate(ms / 1000, usegmt=True)


@pytest.mark.parametrize("off,ok", [(0, True), (4000, True), (-5000, True), (H, False), (-H, False), (7000, False)])
def test_fix_server_time_must_agree_with_the_answer_date(make, off, ok):
    cl, clk = server(make, 0, rows=rows_to(LAST))
    dated(cl, stamp(T0 - T0 % 1000 + off))
    if ok:
        assert cl.klines("SYN", "1h").attrs["clock"]["http_date_diff_ms"] == -off
    else:
        unverified(lambda: cl.klines("SYN", "1h"), "sync_failed")
        assert "Date header" in cl.clock_status()["last_failure"]["detail"]


@pytest.mark.parametrize("text", ["", "nonsense", "Tue, 99 Foo 9999 99:99:99 GMT", None])
def test_fix_unreadable_date_is_no_comparison(make, text):
    cl, clk = server(make, 0)
    if text is not None:
        dated(cl, text)
    cl.now_ms()
    assert cl.clock_status()["verified"] and cl.clock_status()["http_date_diff_ms"] is None


# ------------------------------------------------------------------ 4. quote age
@pytest.mark.parametrize("step", [H, -H, 60_000, -60_000])
def test_fix_local_clock_step_does_not_change_a_quote_age(make, step):
    cl, clk = make([DOWN])
    lm = L.LiveMarket(["SYN"], "1h", client=cl)
    q = lm.quote("SYN")
    clk.step(step)
    clk.mono += 3
    assert q.age_s() == 3 and lm.quote("SYN") is q


def test_fix_ws_quote_gets_old_on_the_elapsed_clock_although_the_local_clock_is_set_back(make):
    cl, clk = make([DOWN])
    lm = L.LiveMarket(["SYN"], "1h", client=cl)
    lm._on_ws("quote", {"symbol": "SYN", "bid": 1.0, "ask": 1.1, "bid_qty": 1.0, "ask_qty": 1.0})
    old = lm.quotes["SYN"]
    clk.advance(60)
    clk.step(-60_000)                                             # looks 0 s old to the local clock
    assert old.age_s() == 60 and lm.quote("SYN") is not old       # a new quote is fetched instead


def test_keep_record_of_a_quote_has_no_process_clock(make):
    cl, clk = make([DOWN])
    d = L.take_snapshot(cl, "SYN").to_dict()
    assert "received_mono" not in d and d["received_ms"] == T0
    assert L.MarketSnapshot("x", "SYN", T0 - 60_000, 1, 2, 1, 1).age_s() == 60


# ------------------------------------------------------------------ exits keep working
class Held:
    pair, effective_stop, stop_loss, trailing_stop, take_profit = "SYN", 150.0, 150.0, 0.0, 999.0


def test_keep_quotes_need_no_exchange_clock(make):
    cl, clk = make([DOWN])
    assert L.LiveMarket(["SYN"], "1h", client=cl).quote("SYN").bid == 100 and cl.session.times() == 0


@pytest.mark.parametrize("stop,action", [(150.0, "SELL"), (50.0, "HOLD")])
def test_fix_held_position_is_still_managed_on_quotes(make, tmp_path, monkeypatch, stop, action):
    """The real trader path for a held pair: refused candles must not stop stop-loss checks."""
    cl, clk = make([DOWN], rows_to(FORMING), wall=T0 + H)
    lm, eng, now = engine(tmp_path, clk, cl)
    t = eng.trader
    sold = []
    pos = Held()
    pos.effective_stop = stop
    monkeypatch.setattr(PaperTrader, "positions", property(lambda self: {"SYN": pos}))
    monkeypatch.setattr(t, "_sell", lambda p, px, reason: sold.append((px, reason)) or {"action": "SELL"})
    monkeypatch.setattr(t, "_mark", lambda *a, **k: None)
    out = t._process_pair("SYN")
    assert out[0]["action"] == action and sold == ([(100.0, "stop_loss")] if action == "SELL" else [])


def test_fix_flat_pair_takes_no_new_decision(make, tmp_path):
    cl, clk = make([DOWN], rows_to(FORMING, 400), wall=T0 + H)
    lm, eng, now = engine(tmp_path, clk, cl)
    out = eng.step()
    assert out["observed"] == [] and len(out["errors"]) == 1 and "ClockUnverifiedError" in out["errors"][0]
    assert [d["action"] for d in out["trader"]] == ["ERROR"] or all(d["action"] not in ("BUY", "WAIT") for d in out["trader"])
    state = json.loads((tmp_path / "engine_state.json").read_text(encoding="utf-8"))
    assert state["feed_health"]["clock"]["state"] == "never_synchronized" and not (tmp_path / "observations").exists()


# ------------------------------------------------------------------ 5. records and reports
def test_fix_records_and_reports_carry_the_clock(make, tmp_path):
    cl, clk = server(make, 7, rows=rows_to(LAST, 400))
    lm, eng, now = engine(tmp_path, clk, cl)
    assert eng.step()["observed"] == ["SYN"]
    obs = [json.loads(x) for f in (tmp_path / "observations").glob("*.jsonl") for x in f.read_text(encoding="utf-8").splitlines()]
    assert obs[0]["clock"]["verified"] is True and obs[0]["clock"]["offset_ms"] == 7
    cl.session.answers = [DOWN]
    clk.step(H)                                                   # second sample: degraded
    eng.step()
    feed = M.data_feed(str(tmp_path))
    assert feed["exchange_clock"]["verified"] is False and feed["samples_without_verified_clock"] == 1 and feed["samples"] == 2
    span = timedelta(days=1)
    sec = FR.market_section(str(tmp_path), now() - span, now() + span, 60.0)
    assert sec["exchange_clock"] == "last_verified_offset" and sec["samples_without_verified_clock"] == 1
    assert sec["candles_without_verified_clock"] == 0 and sec["completed_candles_processed"] == 1


def test_fix_old_records_count_as_not_verified(tmp_path):
    for name, row in (("feed_health", {"time": "2026-11-30T00:00:00+00:00", "buffers": {}, "rest": {}}),
                      ("observations", {"observed_utc": "2026-11-30T00:00:00+00:00", "pair": "SYN", "snapshot": {"spread_bps": 1.0}})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "2026-11-30.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    feed = M.data_feed(str(tmp_path))
    assert feed["exchange_clock"]["state"] == "not_recorded" and feed["samples_without_verified_clock"] == 1
    at = datetime(2026, 11, 30, tzinfo=timezone.utc)
    sec = FR.market_section(str(tmp_path), at - timedelta(days=1), at + timedelta(days=1), 60.0)
    assert sec["exchange_clock"] == "not_recorded" and sec["candles_without_verified_clock"] == 1


@pytest.mark.parametrize("good", [True, False])
def test_fix_startup_report_does_not_call_an_unknown_offset_zero(make, tmp_path, good):
    rows = rows_to(LAST, 400)
    cl, clk = server(make, 0, rows=rows) if good else make([DOWN], rows)
    lm, eng, now = engine(tmp_path / "dep", clk, cl)
    sess = S.ForwardSession(str(tmp_path / "dep"), ["SYN"], "1h", 60.0, lambda: eng, {"test": True}, now_fn=now, sleep_fn=lambda s: None)
    start = sess.start()
    sess.engine = eng
    captured = {}
    real = S.R.render

    def render(title, sections):
        captured.update(sections["Health checks"])
        return real(title, sections)
    S.R.render, _ = render, None
    try:
        sess.startup_report(start)
    finally:
        S.R.render = real
    assert captured["exchange_clock_offset_ms"] == (0 if good else None) and captured["exchange_clock"]["verified"] is good


def test_fix_session_start_failure_is_logged(make, monkeypatch, caplog, tmp_path):
    import run_forward_session as RF
    cl, clk = make([DOWN])
    monkeypatch.setattr(RF, "LiveMarket", lambda *a, **k: L.LiveMarket(["SYN"], "1h", client=cl))
    monkeypatch.setattr(RF, "STATE_ROOT", str(tmp_path))
    made = []

    class Fake:
        session_id = "x"

        def __init__(self, dep, symbols, interval, every, make_engine, cfg):
            self.make = make_engine

        def start(self):
            made.append(self.make())

        def run(self, **k):
            return {}
    monkeypatch.setattr(RF, "ForwardSession", Fake)
    caplog.set_level(logging.WARNING)
    assert RF.main(["--symbols", "SYN", "--steps", "1"]) == 0 and len(made) == 1
    said = [r.getMessage() for r in caplog.records if "first exchange clock synchronization failed" in r.getMessage()]
    assert len(said) == 1 and "sync_failed" in said[0] and SECRET not in said[0]


# ------------------------------------------------------------------ 6. market pulse
# INSTALL 14 Dec: a staged run names its copies (OF2_STAGE_PULSE, OF2_STAGE); installed, the pulse script lives two
# folders above the app, as on this PC. A missing script fails the import loudly.
_APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def pulse(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(os.environ.get("OF2_STAGE_PULSE") or os.path.dirname(os.path.dirname(_APP_DIR)))
    import onlyfunds_market_pulse as P
    monkeypatch.setattr(P, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(P, "CACHE", str(tmp_path / "btc_spot.json"))
    monkeypatch.setattr(P, "APP", os.environ.get("OF2_STAGE") or _APP_DIR)
    return P


def at(clk):
    return lambda: datetime.fromtimestamp(clk.wall / 1000, timezone.utc)


def test_fix_pulse_uses_the_verified_exchange_hour(make, pulse, tmp_path):
    cl, clk = server(make, 0, rows=rows_to(FORMING, 26))
    assert pulse.refresh(client=cl, clock=at(clk), sources=("hourly",)) == []
    doc = json.loads((tmp_path / "btc_spot.json").read_text(encoding="utf-8"))
    assert doc["hourly"]["exchange_clock"]["state"] == "verified" and cl.session.times() == 1
    assert doc["hourly"]["observed_utc"] == datetime.fromtimestamp(FORMING / 1000, timezone.utc).isoformat()


@pytest.mark.parametrize("wall", [T0, T0 + H, T0 - H])
def test_fix_pulse_refuses_without_a_verified_clock(make, pulse, tmp_path, wall):
    cl, clk = make([DOWN], rows_to(FORMING, 26), wall=wall)
    problems = pulse.refresh(client=cl, clock=at(clk), sources=("hourly",))
    assert len(problems) == 1 and "exchange clock not verified" in problems[0] and not (tmp_path / "btc_spot.json").exists()


def test_fix_pulse_with_a_fast_local_clock_keeps_to_the_exchange_hour(make, pulse):
    cl, clk = make([{"serverTime": T0}], rows_to(FORMING, 26), wall=T0 + H)
    got = pulse._read_hourly(cl, at(clk))
    assert got["observed_utc"] == datetime.fromtimestamp(FORMING / 1000, timezone.utc).isoformat()
    assert got["exchange_clock"]["offset_ms"] == -H


def test_fix_pulse_refuses_a_client_without_status(pulse):
    class Old:
        stats = {}

        def klines(self, *a, **k):
            raise AssertionError("must not be asked")
    problems = pulse.refresh(client=Old(), clock=lambda: datetime.now(timezone.utc), sources=("hourly",))
    assert problems == ["Binance hourly: this client cannot show that the exchange clock is verified"]


# ------------------------------------------------------------------ evidence covers everything held
def test_fix_one_unverified_response_taints_the_held_history():
    class Mixed:
        stats, ok = {}, True

        def klines(self, symbol, interval, limit):
            f = frame(1, 2, 3)
            f.attrs["clock"] = {"state": "verified" if self.ok else "never_synchronized", "verified": self.ok, "reasons": []}
            return f
    c = Mixed()
    lm = L.LiveMarket(["SYN"], "1h", client=c)
    assert lm.completed_klines("SYN").attrs["clock"]["verified"]
    c.ok = False
    lm.completed_klines("SYN")
    c.ok = True
    clock = lm.completed_klines("SYN").attrs["clock"]
    assert not clock["verified"] and clock["reasons"] == ["older_candles_unverified"]
    assert lm.feed_health()["candle_clock"]["SYN"]["verified"] is False


def test_fix_backfilled_rows_without_evidence_taint_the_history():
    class C:
        stats = {}

        def klines(self, symbol, interval, limit):
            f = frame(1, 2, 5)
            f.attrs["clock"] = {"state": "verified", "verified": True, "reasons": []}
            return f

        def klines_range(self, symbol, interval, start, end):
            return frame(3, 4)
    lm = L.LiveMarket(["SYN"], "1h", client=C())
    assert lm.completed_klines("SYN").attrs["clock"]["reasons"] == ["older_candles_unverified"]


# ------------------------------------------------------------------ threads (real threads, real time, no network)
class Wire:
    """Thread-safe fake exchange on the real clocks; ``up`` switches /time; ``delay`` is real."""

    def __init__(self, offset=0, delay=0.0):
        self.offset, self.delay, self.up, self.n, self.active, self.most, self.lock = offset, delay, True, 0, 0, 0, threading.Lock()

    def get(self, url, params=None, timeout=None):
        assert url.endswith("/api/v3/time")
        with self.lock:
            self.n += 1
            self.active += 1
            self.most = max(self.most, self.active)
        try:
            if self.delay:
                __import__("time").sleep(self.delay)
            if not self.up:
                raise requests.ConnectionError("down")
            r = requests.Response()
            r.status_code = 200
            r._content = json.dumps({"serverTime": L.utc_now_ms() + self.offset}).encode()
            return r
        finally:
            with self.lock:
                self.active -= 1


def run_threads(n, work):
    errors, gate = [], threading.Barrier(n)

    def body(i):
        try:
            gate.wait(10)
            work(i)
        except BaseException as exc:                              # surfaced below
            errors.append(repr(exc))
    ts = [threading.Thread(target=body, args=(i,), daemon=True) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(20)
    assert not any(t.is_alive() for t in ts), "a thread did not finish (deadlock?)"
    assert errors == []


def test_fix_threads_share_one_first_synchronization():
    w = Wire(offset=7000, delay=0.1)
    cl = L.BinancePublicClient(session=w, sleep=lambda s: None, min_interval=0)
    run_threads(16, lambda i: cl.now_ms())
    assert w.n == 1 and w.most == 1 and cl.clock_status()["verified"]


def test_fix_threads_never_see_a_torn_clock():
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)                                   # switch threads as often as possible
    try:
        torn_clock()
    finally:
        sys.setswitchinterval(before)


def torn_clock():
    w = Wire(offset=5000)
    cl = L.BinancePublicClient(session=w, sleep=lambda s: None, min_interval=0)
    cl.now_ms()
    bad = []

    def work(i):
        for k in range(300):
            if i < 2:
                w.offset = 5000 if k % 2 else 900_000
                cl.sync_time()
                continue
            now = cl.now_ms()
            ev = cl._clock_evidence(now)                          # belongs to this thread's own read
            s = cl.clock_status()
            for x in (ev, s):
                if "offset_not_from_last_sync" in x["reasons"] or x["now_ms"] - x["local_ms"] != x["offset_ms"]:
                    bad.append(x)
            if ev["now_ms"] != now:
                bad.append(("foreign", now, ev["now_ms"]))
    run_threads(10, work)
    assert bad == []


def test_keep_status_is_answered_while_a_synchronization_hangs():
    w = Wire(delay=1.5)
    cl = L.BinancePublicClient(session=w, sleep=lambda s: None, min_interval=0)
    lm = L.LiveMarket(["SYN"], "1h", client=cl)
    t = threading.Thread(target=cl.now_ms, daemon=True)
    t.start()
    started = __import__("time").monotonic()
    while w.active == 0 and __import__("time").monotonic() - started < 5:
        pass
    before = __import__("time").monotonic()
    assert lm.feed_health()["clock"]["verified"] is False
    assert __import__("time").monotonic() - before < 0.7
    t.join(10)
    assert not t.is_alive()


def test_keep_threads_failing_and_recovering_end_verified_and_log_is_bounded(caplog, monkeypatch):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(L, "SYNC_FAILURE_RETRY_S", 0)   # MERGE 14 Dec: every read may retry, as in R2, to load the locks
    w = Wire()
    w.up = False
    cl = L.BinancePublicClient(session=w, sleep=lambda s: None, min_interval=0, max_retries=1)
    run_threads(8, lambda i: [cl.now_ms() for _ in range(25)])
    assert cl.clock_status()["failures_since_sync"] == 200 and not cl.clock_status()["verified"]
    w.up = True
    run_threads(8, lambda i: cl.now_ms())
    assert cl.clock_status()["verified"] and cl.clock_status()["failures_since_sync"] == 0
    assert len(warnings(caplog)) <= 18                            # one line per state; a simultaneous first read may repeat it


def test_keep_markets_on_threads_hold_the_same_candles(make):
    cl, clk = server(make, 0, rows=rows_to(LAST, 60))
    lm = L.LiveMarket(["A", "B"], "1h", client=cl)
    run_threads(8, lambda i: [lm.completed_klines("AB"[i % 2]) for _ in range(20)])
    for s in "AB":
        assert len(lm.buffers[s].rows) == 60 and lm.completed_klines(s).attrs["clock"]["verified"] is True
