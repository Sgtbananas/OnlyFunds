"""Regression tests for the 21 November audit fixes. Offline: synthetic data, temporary state, network blocked."""
import copy
import json
import os
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import joblib
import pandas as pd
import pytest
import requests

from core import core_data, model_integrity, paper_trader as PT, venues
from core import session as SESSION
from core.forward import ForwardPaperEngine, ShadowTracker
from core.live_data import CandleBuffer, FeedError, LiveMarket
from core.nonkyc_client import NonKYCPublicClient, pegged_markets
from core.paper_trader import PaperSettings, PaperTrader
from core.positions import ExitRules
from core.risk_manager import RiskLimits
from tests.test_paper_trader import Market, make
from tests.test_shadow_monitoring import _days, _state
import shadow_health as SH


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(requests.Session, "request",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used")))


ROW = pd.Series({"ATR": 1.0, "signal": 1.0, "confidence": 1.0, "regime": "test", "strategy": "test"})


def place(trader, market, *, before_bar=True):
    """Open one position at the current bar. ``before_bar`` dates it before the next bar opens."""
    price = float(market.df["Close"].iloc[market.i])
    assert trader._buy("SYN", ROW, price)["action"] == "BUY"
    if before_bar:
        trader.ledger["positions"]["SYN"]["entry_time"] = market.df["timestamp"].iloc[market.i - 2].isoformat()
    trader.ledger["last_bar"]["SYN"] = int(market.df["created_at"].iloc[market.i])
    trader.save()
    return trader.positions["SYN"]


def set_bar(market, index, **values):
    for column, value in values.items():
        market.df.loc[market.df.index[index], column] = value


# ------------------------------------------------------------------------------------ paper trader
def test_unselected_pair_journals_its_pending_signal_once(tmp_path):
    market = Market(start_bar=426)
    trader = make(tmp_path, market)
    rejected = []
    trader.on_rejected = rejected.append
    trader.quote_fn = lambda pair: (_ for _ in ()).throw(ConnectionError("outage"))
    trader.step(["SYN"])
    assert "SYN" in trader.ledger["pending_entry_records"]
    trader.step([])
    trader.step([])
    assert [r["reason"] for r in rejected] == ["entry quote recovery cancelled: pair no longer selected"]
    assert trader.ledger["pending_entry_quotes"] == {} and trader.ledger["pending_entry_records"] == {}


def test_cash_limited_buy_never_overspends(tmp_path):
    market = Market()
    settings = PaperSettings(interval="5m", lookback=400, mode="experimental",
                             risk=RiskLimits(kill_switch_file=str(tmp_path / "KS"), risk_per_trade=0.05,
                                             max_position_pct=1.0, max_exposure_pct=1.0, max_cost_to_risk=10.0))
    trader = PaperTrader(settings, str(tmp_path), data_fn=market.klines, price_fn=market.price, now_fn=market.now)
    assert trader._buy("SYN", ROW, 100.0)["action"] == "BUY"
    assert trader.ledger["cash"] >= -1e-9 and trader.reconcile() == []


def test_buy_is_capped_to_the_size_quoted_at_the_ask(tmp_path):
    market = Market()
    trader = make(tmp_path, market)
    trader.quote_fn = lambda pair: SimpleNamespace(bid=99.9, ask=100.0, max_buy_qty=0.05)
    assert trader._live_quote("SYN")[3] == "quote"
    assert trader._buy("SYN", ROW, 100.0)["qty"] == pytest.approx(0.05)


def test_cost_filter_includes_the_live_spread(tmp_path):
    market = Market(start_bar=426)
    trader = make(tmp_path, market)
    trader.quote_fn = lambda pair: SimpleNamespace(bid=market.price(pair) * 0.99, ask=market.price(pair) * 1.01)
    seen = []
    real = trader.risk.costs_acceptable

    def spy(price, stop, fee, slip, stop_slip):
        seen.append(slip)
        return real(price, stop, fee, slip, stop_slip)

    trader.risk.costs_acceptable = spy
    for _ in range(300):
        trader.step(["SYN"])
        market.i += 1
        if seen:
            break
    assert seen and seen[0] == pytest.approx(trader.settings.slippage_pct + 0.02 / 1.01)


def test_pre_entry_wick_in_the_entry_bar_cannot_stop_a_late_entry(tmp_path):
    market = Market()
    trader = make(tmp_path, market)
    pos = place(trader, market, before_bar=False)
    late_entry = market.df["timestamp"].iloc[market.i + 1] + timedelta(minutes=2, seconds=30)   # halfway through the bar
    trader.ledger["positions"]["SYN"]["entry_time"] = late_entry.isoformat()
    trader.save()
    market.i += 1
    close = pos.entry_price * 1.0001
    set_bar(market, market.i, Open=close, High=close * 1.0001, Low=pos.stop_loss * 0.9, Close=close)
    set_bar(market, market.i + 1, Open=close)
    trader.step(["SYN"])
    assert not any("stop" in t["exit_reason"] for t in trader.ledger["trades"])


def test_exit_waits_for_a_fresh_price_after_an_outage(tmp_path):
    market = Market()
    trader = make(tmp_path, market)
    pos = place(trader, market)
    market.i += 1
    open_price = pos.entry_price * 1.0001
    set_bar(market, market.i, Open=open_price, High=open_price, Low=pos.stop_loss * 0.99, Close=open_price)
    real_clock, real_price = trader.now_fn, trader.price_fn
    trader.now_fn = lambda: real_clock() + timedelta(hours=3)
    trader.price_fn = lambda pair: (_ for _ in ()).throw(ConnectionError("outage"))
    trader.step(["SYN"])
    assert trader.ledger["trades"] == [] and trader.ledger["pending_exits"]["SYN"] == "stop_loss"
    fresh = pos.stop_loss * 0.8                         # the market fell further during the outage
    trader.now_fn, trader.price_fn = real_clock, lambda pair: fresh
    trader.step(["SYN"])
    assert trader.ledger["trades"][-1]["exit_price"] == pytest.approx(fresh * (1 - trader.settings.stop_slippage_pct))


def test_max_drawdown_survives_archiving(tmp_path, monkeypatch):
    monkeypatch.setattr(PT, "MAX_EQUITY_POINTS", 3)
    trader = make(tmp_path, Market())
    trader.ledger["equity_history"] = [{"time": str(i), "equity": v} for i, v in enumerate((100, 50, 90, 95, 96, 97))]
    trader.save()
    assert len(trader.ledger["equity_history"]) == 3
    assert trader.metrics()["max_drawdown_pct"] == pytest.approx(50.0)


def test_crash_between_archive_and_ledger_save_leaves_no_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(PT, "MAX_DECISIONS", 2)
    trader = make(tmp_path, Market())
    trader.ledger["decisions"] = [{"n": n} for n in range(4)]
    trader.save()
    trader.ledger["decisions"] += [{"n": 4}, {"n": 5}]
    before_crash = copy.deepcopy(trader.ledger)
    trader._archive_overflow("decisions", 2)            # appended, then the process dies before the ledger is saved
    trader.ledger = before_crash
    trader.save()
    path = os.path.join(str(tmp_path), "archive", "decisions.jsonl")
    with open(path, encoding="utf-8") as f:
        assert [json.loads(x)["n"] for x in f] == [0, 1, 2, 3]


def test_new_day_baseline_uses_a_fresh_price(tmp_path):
    market = Market()
    trader = make(tmp_path, market)
    pos = place(trader, market)
    trader.ledger["last_prices"]["SYN"] = pos.entry_price * 2      # an old, too-high mark
    trader.ledger["day"] = "2000-01-01"
    trader.price_fn = lambda pair: pos.entry_price
    trader._roll_day()
    assert trader.ledger["day_start_equity"] == pytest.approx(trader.ledger["cash"] + pos.qty * pos.entry_price)


# ------------------------------------------------------------------------------------ forward engine
def _bars(n, start=1_000_000 * 3_600_000):
    return pd.DataFrame({"created_at": [start + (i + 1) * 3_600_000 for i in range(n)], "Open": [100.0] * n,
                         "High": [100.5] * n, "Low": [99.5] * n, "Close": [100.0] * n})


def test_shadow_time_stop_works_across_separate_updates(tmp_path):
    rules = ExitRules(stop_atr_mult=10, tp_atr_mult=10, use_trailing=False, max_hold_bars=2)
    tracker = ShadowTracker(str(tmp_path / "shadow.json"), rules, 0.002, 0.0005, 0.002)
    tracker.record({"pair": "SYN", "strategy": "s", "atr": 5.0, "ref_buy": 100.0, "interval": "1h",
                    "candle_ms": 1_000_000 * 3_600_000})
    bars = _bars(4)
    done = []
    for n in range(1, 5):
        done += tracker.update("SYN", bars.head(n))
    assert [d["exit_reason"] for d in done] == ["time_stop"] and done[0]["bars"] == 3


def test_shadow_record_from_the_trader_step_is_saved_immediately(tmp_path):
    engine = ForwardPaperEngine.__new__(ForwardPaperEngine)
    rules = ExitRules()
    engine.shadow = ShadowTracker(str(tmp_path / "shadow.json"), rules, 0.002, 0.0005, 0.002)
    engine.symbols, engine.dir, engine.state_path = [], str(tmp_path), str(tmp_path / "engine.json")
    engine.state = {"last_observed_ms": {}, "steps": 0, "errors": 0}
    engine.now_fn = lambda: datetime(2026, 11, 21, tzinfo=timezone.utc)
    engine.live = SimpleNamespace(feed_health=lambda: {})

    def trader_step(symbols):
        engine.shadow.record({"pair": "SYN", "strategy": "s", "atr": 1.0, "ref_buy": 100.0, "interval": "1h",
                              "candle_ms": 1})
        return []

    engine.trader = SimpleNamespace(step=trader_step)
    engine.step()
    with open(tmp_path / "shadow.json", encoding="utf-8") as f:
        assert len(json.load(f)["open"]) == 1


# ------------------------------------------------------------------------------------ live data
def _candle(t):
    return {"created_at": t, "Open": 1.0, "High": 2.0, "Low": 1.0, "Close": 1.5, "Volume": 1.0}


def test_failed_backfill_is_retried_on_the_next_refresh():
    step = 3_600_000
    rows = [_candle(step), _candle(4 * step)]

    class Client:
        fail = True
        stats = {}

        def klines(self, symbol, interval, limit):
            return pd.DataFrame(rows)

        def klines_range(self, symbol, interval, start, end):
            if self.fail:
                raise FeedError("timeout")
            return pd.DataFrame([_candle(2 * step), _candle(3 * step)])

    client = Client()
    market = LiveMarket(["SYN"], "1h", client=client)
    assert len(market.refresh_candles("SYN")) == 2
    assert market.buffers["SYN"].pending_gaps and market.health["backfill_failures"] == 1
    client.fail = False
    assert list(market.refresh_candles("SYN")["created_at"]) == [step, 2 * step, 3 * step, 4 * step]
    assert market.buffers["SYN"].pending_gaps == []


def test_candle_buffer_is_safe_with_two_threads_and_drops_duplicates():
    step = 3_600_000
    buffer = CandleBuffer("SYN", "1h", maxlen=500)
    errors = []

    def writer(offset):
        try:
            for i in range(800):
                buffer.add(_candle((i * 2 + offset) * step))
        except Exception as exc:
            errors.append(exc)

    def reader():
        try:
            for _ in range(100):
                buffer.to_frame()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(o,)) for o in (0, 1)] + [threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    times = [r["created_at"] for r in buffer.rows]
    assert errors == [] and len(times) == len(set(times)) == 500 and times == sorted(times)
    assert buffer._times == set(times)
    assert buffer.add(_candle(times[-1])) == "duplicate"


# ------------------------------------------------------------------------------------ session, health, models
def test_reused_process_id_is_not_treated_as_the_old_session():
    created = SESSION.process_create_time(os.getpid())
    assert created is not None
    assert SESSION.session_process_alive({"pid": os.getpid(), "process_created": created})
    assert not SESSION.session_process_alive({"pid": os.getpid(), "process_created": created - 1000})
    assert SESSION.session_process_alive({"pid": os.getpid()})      # an older record stays on the safe side


def test_missed_day_alerts_then_becomes_a_listed_past_gap(tmp_path):
    _state(tmp_path, _days("2026-11-03", "2026-11-05"))
    first = SH.check(str(tmp_path), now=datetime(2026, 11, 5, 6, tzinfo=timezone.utc))
    assert not first["ok"] and "missed:2026-11-04" in [i["key"] for i in first["issues"]]
    other = tmp_path / "later"
    other.mkdir()
    _state(other, _days("2026-11-03", "2026-11-05", "2026-11-06"))
    later = SH.check(str(other), now=datetime(2026, 11, 6, 6, tzinfo=timezone.utc))
    assert later["ok"], later["findings"]
    assert later["past_missed_days"] == ["2026-11-04"] and any("2026-11-04" in x for x in later["info"])


def test_model_is_loaded_only_with_a_matching_fingerprint(tmp_path):
    path = str(tmp_path / "model.pkl")
    assert model_integrity.verified(path)               # nothing to load
    joblib.dump({"model": None}, path)
    assert not model_integrity.verified(path)           # no fingerprint
    model_integrity.record(path)
    assert model_integrity.verified(path)
    with open(path, "ab") as f:
        f.write(b"changed")
    assert not model_integrity.verified(path)


# ------------------------------------------------------------------------------------ NonKYC and the app
class Response:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body


def test_one_bad_market_row_does_not_remove_the_list():
    good = {"symbol": "BTC/USDT", "isActive": True, "priceDecimals": 2, "quantityDecimals": 6, "minimumQuantity": 0.1}
    rows = [good, "not a row", dict(good, symbol="BAD/USDT", quantityDecimals=None), {"symbol": "/USDT"}]
    session = SimpleNamespace(request=lambda *a, **k: Response(rows), trust_env=True)
    assert list(NonKYCPublicClient(session).get_markets()) == ["BTCUSDT"]


def test_stablecoins_and_pegged_assets_are_identified():
    infos = {n: SimpleNamespace(base_ccy=b) for n, b in (("USDCUSDT", "USDC"), ("PAXGUSDT", "PAXG"), ("BTCUSDT", "BTC"))}
    assert pegged_markets(SimpleNamespace(get_markets=lambda: infos)) == {"USDCUSDT", "PAXGUSDT"}


def test_research_buttons_are_off_on_the_paper_data_venue(tmp_path, monkeypatch):
    from tests.test_app import FakeExchange, button, run_app
    monkeypatch.setenv("OF2_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("OF2_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(core_data, "_client", FakeExchange())
    monkeypatch.setattr(venues, "PAPER_DATA_VENUE", "nonkyc")
    monkeypatch.setattr(venues, "ACTIVE_VENUES", ("nonkyc",))
    at = run_app()
    for label in ("Train ML filter", "Compare rule-only", "Compare strategies", "Run optimisation"):
        assert button(at, label).disabled, label
    assert any("too thin to train on" in w.value for w in at.warning)
