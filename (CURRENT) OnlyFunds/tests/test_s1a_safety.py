"""S1a safety batch: user preferences never touch frozen config; hard three-position ceiling in the backend; guarded
kill-switch clearing that never reports a resumption the backend has not confirmed."""
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from core.paper_trader import PaperSettings, PaperTrader, ledger_lock
from core.positions import Position
from core.risk_manager import RiskLimits
from core.safety_halt import (DRAWDOWN, HOLD_RELEASE_PHRASE, MANUAL, RESUME_PHRASE, clear_kill_switch, entry_status,
                              read_halt, release_entry_hold)
from core.safety_limits import MAX_OPEN_POSITIONS_CEILING
from tests.test_audit_risk import MultiMarket, limits, trader as multi_trader
from tests.test_paper_trader import no_network  # noqa: F401
from utils import user_settings
from utils.config import Config

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(APP_ROOT, "config", "config.yaml")
FROZEN = os.path.join(APP_ROOT, "research", "shadow", "FROZEN.json")
NOW = datetime(2026, 11, 5, 12, 0, tzinfo=timezone.utc)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


# ------------------------------------------------------------------ 1. user preferences
def test_user_settings_round_trip(tmp_path):
    p = user_settings.settings_path(str(tmp_path))
    assert user_settings.load(p) == {}
    user_settings.save(p, {"pairs": ["BTCUSDT", "ETHUSDT"]})
    user_settings.save(p, {"ui_mode": "simple"})
    assert user_settings.load(p) == {"pairs": ["BTCUSDT", "ETHUSDT"], "ui_mode": "simple"}
    assert not os.path.exists(p + ".tmp")


@pytest.mark.parametrize("key,value", [("profile", "Aggressive"), ("risk", {"risk_per_trade": 0.05}),
                                       ("max_open_positions", 20), ("risk_per_trade", 0.015),
                                       ("stop_atr_mult", 0.5), ("strategy", "auto"), ("default_interval", "5m"),
                                       ("kill_switch_file", ""), ("trading", {"mode": "live"})])
def test_user_settings_refuse_anything_not_allow_listed(tmp_path, key, value):
    p = user_settings.settings_path(str(tmp_path))
    with pytest.raises(ValueError):
        user_settings.save(p, {key: value})
    with pytest.raises(ValueError):   # one bad key spoils the whole update; nothing is written
        user_settings.save(p, {"pairs": ["BTCUSDT"], key: value})
    assert not os.path.exists(p)


@pytest.mark.parametrize("updates", [{"ui_mode": "expert"}, {"pairs": "BTCUSDT"}, {"pairs": []},
                                     {"pairs": ["btcusdt"]}, {"pairs": ["BTCUSDT", "BTCUSDT"]},
                                     {"pairs": ["BTC/USDT"]}, {"pairs": [1]}, {}])
def test_user_settings_refuse_invalid_values(tmp_path, updates):
    with pytest.raises(ValueError):
        user_settings.save(user_settings.settings_path(str(tmp_path)), updates)


def test_user_settings_load_ignores_unknown_and_invalid_keys(tmp_path):
    p = user_settings.settings_path(str(tmp_path))
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"pairs": ["SOLUSDT"], "ui_mode": "expert", "risk": {"risk_per_trade": 0.05},
                   "max_open_positions": 20, "profile": "Aggressive"}, f)
    assert user_settings.load(p) == {"pairs": ["SOLUSDT"]}


@pytest.mark.parametrize("text", ["{not json", "[1, 2]", "", "null"])
def test_user_settings_unreadable_file_is_ignored(tmp_path, text):
    p = user_settings.settings_path(str(tmp_path))
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    assert user_settings.load(p) == {}


def test_user_settings_are_never_written_to_config(tmp_path):
    (tmp_path / "config").mkdir()
    with pytest.raises(ValueError):
        user_settings.save(str(tmp_path / "config" / "user_settings.json"), {"pairs": ["BTCUSDT"]})
    with pytest.raises(ValueError):
        user_settings.save(str(tmp_path / "config.yaml"), {"pairs": ["BTCUSDT"]})
    with pytest.raises(ValueError):
        user_settings.save(CONFIG, {"pairs": ["BTCUSDT"]})


def test_saving_preferences_cannot_modify_frozen_config(tmp_path):
    before = sha(CONFIG)
    frozen = json.load(open(FROZEN, encoding="utf-8"))["implementation_sha256"]["config/config.yaml"]
    assert before == frozen
    p = user_settings.settings_path(str(tmp_path))
    user_settings.save(p, {"pairs": ["BTCUSDT"], "ui_mode": "advanced"})
    for bad in ({"risk": {"max_open_positions": 20}}, {"profile": "Aggressive"}, {"trading": {"pairs": ["X"]}}):
        with pytest.raises(ValueError):
            user_settings.save(p, bad)
    assert sha(CONFIG) == before == frozen


def test_app_never_writes_config():
    src = open(os.path.join(APP_ROOT, "main.py"), encoding="utf-8").read()
    assert "cfg.save(" not in src and "Config.save" not in src and "Save as defaults" not in src
    assert "clear_kill_switch()" not in src, "the UI must clear only through core.safety_halt.clear_kill_switch"


# ------------------------------------------------------------------ 2. three-position ceiling
def test_ceiling_equals_the_frozen_config_value():
    cfg = Config(CONFIG)
    assert cfg.section("risk")["max_open_positions"] == MAX_OPEN_POSITIONS_CEILING == 3
    for name, prof in (cfg.as_dict().get("profiles") or {}).items():
        assert "max_open_positions" not in prof, f"profile {name} must not override the position limit"


def test_backend_never_holds_more_than_three_positions_whatever_the_setting(tmp_path):
    m = MultiMarket(pairs=("AAA", "BBB", "CCC", "DDD", "EEE", "FFF"))
    L = limits(tmp_path, risk_per_trade=0.005, max_position_pct=0.15, max_exposure_pct=1.0, max_open_positions=20)
    t = multi_trader(tmp_path, m, L)
    most, ceiling_blocks = 0, 0
    for _ in range(1200):
        for d in t.step(m.pairs):
            if d["action"] == "BLOCKED" and "ceiling" in d["reason"]:
                ceiling_blocks += 1
        most = max(most, len(t.positions))
        assert len(t.positions) <= MAX_OPEN_POSITIONS_CEILING
        assert t.reconcile() == []
        m.i += 1
    assert most == MAX_OPEN_POSITIONS_CEILING, "the test must actually reach the ceiling"
    assert ceiling_blocks > 0, "entries above the ceiling must be refused by the ceiling"


def _flat_trader(tmp_path, **risk):
    lim = dict(kill_switch_file=str(tmp_path / "KILL_SWITCH"))
    lim.update(risk)
    return PaperTrader(PaperSettings(mode="experimental", risk=RiskLimits(**lim)), str(tmp_path / "acct"),
                       data_fn=lambda *a: None, now_fn=lambda: NOW)


def _inject(t, pair, px=100.0, qty=0.1):
    pos = Position(pair=pair, qty=qty, entry_price=px, entry_time=NOW.isoformat(), entry_fee=0.0,
                   atr_at_entry=1.0, stop_loss=px * 0.97, take_profit=px * 1.1)
    t.ledger["cash"] -= pos.cost_basis
    t.ledger["positions"][pair] = pos.to_dict()
    t.ledger["last_prices"][pair] = px


def test_direct_backend_buy_is_refused_at_the_ceiling(tmp_path):
    t = _flat_trader(tmp_path, max_open_positions=20, max_position_pct=1.0, max_exposure_pct=1.0)
    for p in ("AAA", "BBB", "CCC"):
        _inject(t, p)
    cash = t.ledger["cash"]
    row = pd.Series({"ATR": 1.0, "signal": 1.0, "confidence": 1.0, "regime": "trend", "strategy": "x"})
    out = t._buy("DDD", row, 100.0)
    assert out["action"] == "BLOCKED" and "ceiling" in out["reason"]
    assert set(t.ledger["positions"]) == {"AAA", "BBB", "CCC"} and t.ledger["cash"] == cash


def test_below_the_ceiling_the_direct_buy_path_is_unchanged(tmp_path):
    t = _flat_trader(tmp_path, max_open_positions=3, max_position_pct=1.0, max_exposure_pct=1.0)
    _inject(t, "AAA")
    row = pd.Series({"ATR": 1.0, "signal": 1.0, "confidence": 1.0, "regime": "trend", "strategy": "x"})
    out = t._buy("BBB", row, 100.0)
    assert out["action"] == "BUY" and "BBB" in t.ledger["positions"]


# ------------------------------------------------------------------ 3. guarded kill-switch clearing
def _ready(tmp_path, cash=1000.0, peak=1000.0, minutes_ago=5, reliable=True, price_minutes_ago=5, name="acct",
           mode="experimental"):
    """A flat account whose last step was recent and reliable and recorded a recent market price; saved to disk."""
    lim = RiskLimits(kill_switch_file=str(tmp_path / "KILL_SWITCH"))
    t = PaperTrader(PaperSettings(mode=mode, risk=lim), str(tmp_path / name), data_fn=lambda *a: None,
                    now_fn=lambda: NOW)
    t.ledger["peak_equity"] = peak
    t.ledger["day_start_equity"] = cash        # any loss happened on an earlier day
    if cash != t.ledger["initial_capital"]:   # a closed losing trade keeps the ledger reconciled
        t.ledger["trades"].append({"client_id": f"of2-loss-{name}", "pnl": cash - t.ledger["initial_capital"],
                                   "pair": "AAA"})
        t.ledger["cash"] = cash
    if minutes_ago is not None:
        t.ledger["equity_history"].append({"time": (NOW - timedelta(minutes=minutes_ago)).isoformat(),
                                           "equity": cash, "cash": cash, "reliable": reliable})
    if price_minutes_ago is not None:
        seen = (NOW - timedelta(minutes=price_minutes_ago)).isoformat()
        t.ledger["price_info"]["BTCUSDT"] = {"time": seen, "source": "ticker", "recorded": seen}
        t.ledger["last_prices"]["BTCUSDT"] = 100.0
    t.save()
    return t


def _clear(t, phrase=RESUME_PHRASE, tmp_path=None, traders=None, **kw):
    events = os.path.join(os.path.dirname(t.ledger_path), "..", "safety_events.jsonl")
    return clear_kill_switch(phrase, traders or {"experimental": t}, t.risk, events, now_fn=lambda: NOW, **kw), events


def _events(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _assert_still_halted(t, res, events):
    assert not res.cleared
    assert t.risk.kill_switch_active(), "a refused or failed clearing must leave the kill switch engaged"
    assert read_halt(t.risk).active
    assert "kill switch active" in entry_status(t)
    assert "NOT cleared" in res.message and "Trading remains paused" in res.message
    assert _events(events)[-1]["action"] in ("KILL_SWITCH_CLEAR_REFUSED", "KILL_SWITCH_CLEAR_FAILED")


def test_clear_succeeds_only_when_every_check_passes(tmp_path):
    t = _ready(tmp_path, cash=950.0)            # 5% below peak: inside the 10% limit
    t.risk.engage_kill_switch("manual emergency stop from UI")
    assert read_halt(t.risk).kind == MANUAL
    res, events = _clear(t)
    assert res.cleared and res.problems == []
    assert not t.risk.kill_switch_active()
    assert "has NOT resumed" in res.message and "on hold" in res.message and "Auto-run is off" in res.message
    assert [e["action"] for e in _events(events)][-2:] == ["KILL_SWITCH_CLEARING", "KILL_SWITCH_CLEARED"]
    led = json.load(open(t.ledger_path, encoding="utf-8"))
    assert [d["action"] for d in led["decisions"]][-2:] == ["ENTRY_HOLD", "HALT_CLEARED"]
    assert led["entry_hold"]["halt_kind"] == MANUAL
    assert led["peak_equity"] == 1000.0, "clearing never resets the high-water mark"
    assert t.reconcile() == []
    # clearing did NOT resume trading: the persistent hold blocks entries until the separate guarded release
    assert any("entries on hold" in b for b in entry_status(t))
    rel = release_entry_hold(HOLD_RELEASE_PHRASE, {"experimental": t}, t.risk, events, now_fn=lambda: NOW)
    assert rel.cleared, rel.problems
    assert "entry_hold" not in json.load(open(t.ledger_path, encoding="utf-8"))
    assert entry_status(t) == []
    assert _events(events)[-1]["action"] == "ENTRY_HOLD_RELEASED"


@pytest.mark.parametrize("phrase", ["", "resume trading", "RESUME", "yes", None])
def test_clear_refused_without_the_exact_phrase(tmp_path, phrase):
    t = _ready(tmp_path)
    t.risk.engage_kill_switch("manual emergency stop from UI")
    res, events = _clear(t, phrase=phrase)
    _assert_still_halted(t, res, events)
    assert any("phrase" in p for p in res.problems)


def test_clear_refused_while_positions_remain_open(tmp_path):
    t = _ready(tmp_path)
    _inject(t, "AAA")
    t.save()
    t.risk.engage_kill_switch("manual emergency stop from UI")
    res, events = _clear(t)
    _assert_still_halted(t, res, events)
    assert any("open position" in p for p in res.problems)


def test_clear_refused_with_pending_exits(tmp_path):
    t = _ready(tmp_path)
    t.ledger["pending_exits"]["AAA"] = "stop_loss"
    t.save()
    t.risk.engage_kill_switch("manual emergency stop from UI")
    res, events = _clear(t)
    _assert_still_halted(t, res, events)
    assert any("pending" in p for p in res.problems)


@pytest.mark.parametrize("stale", ["unpriced", "unreliable_last_step", "old_last_step"])
def test_clear_refused_when_data_are_stale(tmp_path, stale):
    if stale == "old_last_step":
        t = _ready(tmp_path, minutes_ago=180)
    elif stale == "unreliable_last_step":
        t = _ready(tmp_path, reliable=False)
    else:
        t = _ready(tmp_path)
        t.ledger["unpriced"]["AAA"] = {"since": NOW.isoformat(), "reason": "no fresh price this step"}
        t.save()
    t.risk.engage_kill_switch("manual emergency stop from UI")
    res, events = _clear(t)
    _assert_still_halted(t, res, events)
    assert any("stale" in p or "fresh" in p or "min old" in p for p in res.problems)


def test_clear_refused_when_reconciliation_fails(tmp_path):
    t = _ready(tmp_path)
    t.ledger["cash"] += 5.0          # tampered: cash no longer matches the trade history
    t.save()
    t.risk.engage_kill_switch("manual emergency stop from UI")
    res, events = _clear(t)
    _assert_still_halted(t, res, events)
    assert any("reconciliation failed" in p for p in res.problems)


def test_clear_refused_while_the_drawdown_halt_condition_still_exists(tmp_path):
    t = _ready(tmp_path, cash=850.0, peak=1000.0)     # 15% below the high-water mark
    t.risk.engage_kill_switch("max drawdown hit: equity 850.00")
    assert read_halt(t.risk).kind == DRAWDOWN
    res, events = _clear(t)
    _assert_still_halted(t, res, events)
    assert any("high-water mark" in p for p in res.problems)
    assert json.load(open(t.ledger_path, encoding="utf-8"))["peak_equity"] == 1000.0, "peak is never reset"


def test_clear_refused_while_a_ledger_is_busy(tmp_path):
    t = _ready(tmp_path)
    t.risk.engage_kill_switch("manual emergency stop from UI")
    with ledger_lock(t.ledger_path):
        res, events = _clear(t)
    _assert_still_halted(t, res, events)
    assert any("busy" in p for p in res.problems)


def test_failed_removal_is_never_reported_as_cleared(tmp_path, monkeypatch):
    t = _ready(tmp_path)
    t.risk.engage_kill_switch("manual emergency stop from UI")
    monkeypatch.setattr(t.risk, "clear_kill_switch", lambda: None)   # the file cannot be removed
    res, events = _clear(t)
    _assert_still_halted(t, res, events)
    assert _events(events)[-1]["action"] == "KILL_SWITCH_CLEAR_FAILED"
    led = json.load(open(t.ledger_path, encoding="utf-8"))
    assert not any(d["action"] == "HALT_CLEARED" for d in led["decisions"])


def test_nothing_to_clear_when_inactive(tmp_path):
    t = _ready(tmp_path)
    res, events = _clear(t)
    assert not res.cleared and "not active" in res.problems[0]


def test_entry_status_reports_every_account_level_block(tmp_path):
    t = _flat_trader(tmp_path, max_open_positions=20)
    assert entry_status(t) == []
    for p in ("AAA", "BBB", "CCC"):
        _inject(t, p)
    assert any("open-position limit reached (3/3)" in b for b in entry_status(t))
    t.risk.engage_kill_switch("manual emergency stop from UI")
    assert "kill switch active" in entry_status(t)
    t.ledger["cash"] += 1.0
    assert "ledger reconciliation failed" in entry_status(t)
    a = PaperTrader(PaperSettings(mode="approved", risk=RiskLimits(kill_switch_file=str(tmp_path / "KS2"))),
                    str(tmp_path / "appr"), data_fn=lambda *a: None, now_fn=lambda: NOW)
    assert any("no strategy has passed validation" in b for b in entry_status(a, approved_strategies=0))


# ------------------------------------------------------------------ 4. S1a audit: fail-closed freshness (regressions)
_DROP = object()


def _halted(t):
    t.risk.engage_kill_switch("manual emergency stop from UI")
    return t


def _edit(row, changes):
    for k, v in changes.items():
        if v is _DROP:
            row.pop(k, None)
        else:
            row[k] = v


def _edit_last_step(t, **changes):
    _edit(t.ledger["equity_history"][-1], changes)
    t.save()


def _edit_price(t, **changes):
    _edit(t.ledger["price_info"]["BTCUSDT"], changes)
    t.save()


def _refused_with(t, res, events, needle):
    _assert_still_halted(t, res, events)
    assert any(needle in p for p in res.problems), (needle, res.problems)
    assert any(needle in p for p in _events(events)[-1]["problems"]), "the reason is recorded in the event log"
    assert "entry_hold" not in json.load(open(t.ledger_path, encoding="utf-8")), "no hold is written on refusal"


def test_brand_new_saved_ledger_with_no_steps_is_refused(tmp_path):
    t = _halted(_ready(tmp_path, minutes_ago=None, price_minutes_ago=None))
    res, events = _clear(t)
    _refused_with(t, res, events, "no completed step recorded")


def test_account_without_a_ledger_on_disk_is_refused(tmp_path):
    lim = RiskLimits(kill_switch_file=str(tmp_path / "KILL_SWITCH"))
    t = PaperTrader(PaperSettings(mode="approved", risk=lim), str(tmp_path / "never"), data_fn=lambda *a: None,
                    now_fn=lambda: NOW)
    t.risk.engage_kill_switch("manual emergency stop from UI")
    events = str(tmp_path / "safety_events.jsonl")
    res = clear_kill_switch(RESUME_PHRASE, {"approved": t}, t.risk, events, now_fn=lambda: NOW)
    assert not res.cleared and t.risk.kill_switch_active()
    assert any("no ledger on disk" in p for p in res.problems)
    assert not os.path.exists(t.ledger_path), "a refused clear must not create a ledger"


@pytest.mark.parametrize("change,needle", [
    ({"time": _DROP}, "missing or malformed"),
    ({"time": None}, "missing or malformed"),
    ({"time": ""}, "missing or malformed"),
    ({"time": "not-a-time"}, "missing or malformed"),
    ({"time": "2026-11-05T11:55:00"}, "missing or malformed"),            # no timezone: ambiguous, refused
    ({"time": 1762300000}, "missing or malformed"),                       # a number is not a timestamp
    ({"time": (NOW - timedelta(hours=3)).isoformat()}, "min old"),
    ({"time": (NOW + timedelta(hours=3)).isoformat()}, "in the future"),
    ({"reliable": _DROP}, "not marked reliable"),
    ({"reliable": None}, "not marked reliable"),
    ({"reliable": "true"}, "not marked reliable"),
    ({"reliable": False}, "not marked reliable"),
])
def test_last_step_evidence_must_be_positive(tmp_path, change, needle):
    t = _halted(_ready(tmp_path))
    _edit_last_step(t, **change)
    res, events = _clear(t)
    _refused_with(t, res, events, needle)


@pytest.mark.parametrize("change", [
    "no_price_info",
    {"time": _DROP}, {"time": "garbage"}, {"time": (NOW - timedelta(hours=3)).isoformat()},
    {"time": (NOW + timedelta(hours=3)).isoformat()},
    {"recorded": _DROP}, {"recorded": (NOW - timedelta(hours=3)).isoformat()},
    {"recorded": (NOW + timedelta(hours=3)).isoformat()},
])
def test_a_recent_valid_price_observation_is_required(tmp_path, change):
    t = _halted(_ready(tmp_path))
    if change == "no_price_info":
        t.ledger["price_info"] = {}
        t.save()
    else:
        _edit_price(t, **change)
    res, events = _clear(t)
    _refused_with(t, res, events, "no market price was recorded")


def test_one_valid_account_cannot_carry_an_invalid_one(tmp_path):
    good = _ready(tmp_path, name="good")
    bad = _ready(tmp_path, name="bad", mode="approved", minutes_ago=None, price_minutes_ago=None)
    _halted(good)
    events = os.path.join(str(tmp_path), "safety_events.jsonl")
    res = clear_kill_switch(RESUME_PHRASE, {"experimental": good, "approved": bad}, good.risk, events,
                            now_fn=lambda: NOW)
    assert not res.cleared and good.risk.kill_switch_active()
    assert any(p.startswith("approved account") and "no completed step" in p for p in res.problems)
    assert not any(p.startswith("experimental account") for p in res.problems), "the good account passes"
    for t in (good, bad):
        assert "entry_hold" not in json.load(open(t.ledger_path, encoding="utf-8"))


def test_two_valid_accounts_clear_and_both_are_put_on_hold(tmp_path):
    a = _ready(tmp_path, name="a")
    b = _ready(tmp_path, name="b", mode="approved")
    _halted(a)
    events = os.path.join(str(tmp_path), "safety_events.jsonl")
    res = clear_kill_switch(RESUME_PHRASE, {"experimental": a, "approved": b}, a.risk, events, now_fn=lambda: NOW)
    assert res.cleared, res.problems
    for t in (a, b):
        led = json.load(open(t.ledger_path, encoding="utf-8"))
        assert led["entry_hold"] and led["decisions"][-1]["action"] == "HALT_CLEARED"


def test_unreadable_kill_switch_reason_is_refused(tmp_path):
    t = _ready(tmp_path)
    os.makedirs(t.risk.limits.kill_switch_file)      # exists (switch active) but cannot be read as a file
    events = os.path.join(str(tmp_path), "safety_events.jsonl")
    res = clear_kill_switch(RESUME_PHRASE, {"experimental": t}, t.risk, events, now_fn=lambda: NOW)
    assert not res.cleared and t.risk.kill_switch_active()
    assert any("cannot be read" in p for p in res.problems)


def test_valid_recent_prices_and_state_still_clear(tmp_path):
    t = _halted(_ready(tmp_path, minutes_ago=59, price_minutes_ago=59))
    res, _ = _clear(t)
    assert res.cleared, res.problems


def test_candle_close_price_within_three_intervals_counts(tmp_path):
    t = _halted(_ready(tmp_path))
    t.settings.interval = "1h"
    _edit_price(t, time=(NOW - timedelta(hours=2, minutes=30)).isoformat(), source="candle",
                recorded=(NOW - timedelta(minutes=5)).isoformat())
    res, _ = _clear(t)
    assert res.cleared, res.problems


# ------------------------------------------------------------------ 5. S1a audit: the post-clear entry hold
def _cleared_and_held(tmp_path):
    t = _halted(_ready(tmp_path))
    res, events = _clear(t)
    assert res.cleared
    return t, events


_ROW = {"ATR": 1.0, "signal": 1.0, "confidence": 1.0, "regime": "trend", "strategy": "x"}


def test_hold_blocks_direct_buy_in_a_separate_process(tmp_path):
    t, _ = _cleared_and_held(tmp_path)
    other = PaperTrader(PaperSettings(mode="experimental", risk=t.risk.limits), os.path.dirname(t.ledger_path),
                        data_fn=lambda *a: None, now_fn=lambda: NOW)          # e.g. run_paper.py, started separately
    out = other._buy("BBB", pd.Series(_ROW), 100.0)
    assert out["action"] == "BLOCKED" and "entries on hold" in out["reason"]
    assert not other.ledger["positions"]


def test_hold_blocks_entries_in_the_step_path_but_the_account_keeps_running(tmp_path):
    m = MultiMarket(pairs=("AAA", "BBB", "CCC"))
    L = limits(tmp_path, risk_per_trade=0.005, max_position_pct=0.15, max_exposure_pct=0.6, max_open_positions=3)
    control = multi_trader(tmp_path / "control", m, L)
    held = multi_trader(tmp_path / "held", m, L)
    held.ledger["entry_hold"] = {"since": NOW.isoformat(), "reason": "test hold"}
    held.save()
    buys_control = buys_held = held_blocks = 0
    for _ in range(400):
        buys_control += sum(d["action"] == "BUY" for d in control.step(m.pairs))
        for d in held.step(m.pairs):
            buys_held += d["action"] == "BUY"
            held_blocks += d["action"] == "BLOCKED" and "entries on hold" in d["reason"]
        m.i += 1
    assert buys_control > 0, "the window must contain entries"
    assert buys_held == 0 and held_blocks > 0
    assert held.reconcile() == [] and held.ledger["entry_hold"]


def test_reset_does_not_lift_the_hold(tmp_path):
    t, _ = _cleared_and_held(tmp_path)
    t.reset(500.0)
    led = json.load(open(t.ledger_path, encoding="utf-8"))
    assert led["entry_hold"] and led["initial_capital"] == 500.0


@pytest.mark.parametrize("why", ["phrase", "switch_active", "stale", "reconcile", "position"])
def test_release_is_refused_unless_every_check_passes(tmp_path, why):
    t, events = _cleared_and_held(tmp_path)
    phrase = HOLD_RELEASE_PHRASE
    if why == "phrase":
        phrase = "resume"
    elif why == "switch_active":
        t.risk.engage_kill_switch("manual emergency stop from UI")
    elif why == "stale":
        _edit_last_step(t, time=(NOW - timedelta(hours=3)).isoformat())
    elif why == "reconcile":
        t.ledger["cash"] += 1.0
        t.save()
    elif why == "position":
        _inject(t, "AAA")
        t.save()
    res = release_entry_hold(phrase, {"experimental": t}, t.risk, events, now_fn=lambda: NOW)
    assert not res.cleared and "NOT resumed" in res.message
    assert json.load(open(t.ledger_path, encoding="utf-8"))["entry_hold"], "the hold stays on refusal"
    assert any("entries on hold" in b for b in entry_status(t))
    assert _events(events)[-1]["action"] == "ENTRY_HOLD_RELEASE_REFUSED"


def test_a_save_failure_after_the_hold_never_leaves_entries_unblocked(tmp_path, monkeypatch):
    t = _halted(_ready(tmp_path))
    calls = {"n": 0}
    real_save = t.save

    def flaky_save():
        calls["n"] += 1
        if calls["n"] == 2:     # the hold is saved (call 1); the HALT_CLEARED record (call 2) fails
            raise OSError("disk full")
        real_save()
    monkeypatch.setattr(t, "save", flaky_save)
    with pytest.raises(OSError):
        _clear(t)
    assert json.load(open(t.ledger_path, encoding="utf-8"))["entry_hold"], "hold persisted before the switch went"
    fresh = PaperTrader(PaperSettings(mode="experimental", risk=t.risk.limits), os.path.dirname(t.ledger_path),
                        data_fn=lambda *a: None, now_fn=lambda: NOW)
    assert fresh._buy("BBB", pd.Series(_ROW), 100.0)["action"] == "BLOCKED"


# ------------------------------------------------------------------ 6. S1a final gap: the GLOBAL entry hold
import subprocess  # noqa: E402
import sys  # noqa: E402

from core.paper_trader import quarantine_ledger  # noqa: E402
from core.safety_limits import ENTRY_HOLD_FILE, entry_hold_path, global_entry_hold  # noqa: E402
import core.safety_halt as safety_halt_module  # noqa: E402


def _account(tmp_path, name, mode):
    """A paper account sharing the same kill switch (and so the same global hold) as the _ready() accounts."""
    lim = RiskLimits(kill_switch_file=str(tmp_path / "KILL_SWITCH"), max_position_pct=1.0, max_exposure_pct=1.0)
    return PaperTrader(PaperSettings(mode=mode, risk=lim), str(tmp_path / name), data_fn=lambda *a: None,
                       now_fn=lambda: NOW)


def _blocked_by_hold(t):
    out = t._buy("ZZZ", pd.Series(_ROW), 100.0)
    return out["action"] == "BLOCKED" and "entries on hold" in out["reason"] and "ZZZ" not in t.ledger["positions"]


def test_clear_writes_the_global_hold_before_removing_the_switch(tmp_path):
    t, events = _cleared_and_held(tmp_path)
    path = entry_hold_path(t.risk.limits.kill_switch_file)
    assert os.path.basename(path) == ENTRY_HOLD_FILE and os.path.dirname(path) == str(tmp_path)
    assert global_entry_hold(t.risk.limits.kill_switch_file)["halt_kind"] == MANUAL
    actions = [e["action"] for e in _events(events)]
    assert actions[-2:] == ["KILL_SWITCH_CLEARING", "KILL_SWITCH_CLEARED"]
    assert _events(events)[-2]["global_hold"] == path


@pytest.mark.parametrize("mode", ["approved", "experimental"])
def test_an_account_created_after_clearing_inherits_the_hold(tmp_path, mode):
    t, _ = _cleared_and_held(tmp_path)
    new = _account(tmp_path, f"created-later-{mode}", mode)
    assert "entry_hold" not in new.ledger, "the new ledger has no record of its own"
    assert new._hold_block(), "the global hold applies to it"
    assert _blocked_by_hold(new)
    assert any("entries on hold" in b for b in entry_status(new))
    new.save()   # still held once it exists on disk
    assert _blocked_by_hold(_account(tmp_path, f"created-later-{mode}", mode))


def test_a_new_account_in_a_separate_process_cannot_enter(tmp_path):
    _cleared_and_held(tmp_path)
    code = (
        "import json, sys\n"
        "import pandas as pd\n"
        "from core.paper_trader import PaperSettings, PaperTrader\n"
        "from core.risk_manager import RiskLimits\n"
        "root = sys.argv[1]\n"
        "lim = RiskLimits(kill_switch_file=root + '/KILL_SWITCH', max_position_pct=1.0, max_exposure_pct=1.0)\n"
        "t = PaperTrader(PaperSettings(mode='experimental', risk=lim), root + '/other-process', data_fn=lambda *a: None)\n"
        "row = pd.Series({'ATR': 1.0, 'signal': 1.0, 'confidence': 1.0, 'regime': 'trend', 'strategy': 'x'})\n"
        "out = t._buy('ZZZ', row, 100.0)\n"
        "print(json.dumps({'action': out['action'], 'reason': out['reason'], 'positions': list(t.ledger['positions'])}))\n"
    )
    res = subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path)], cwd=APP_ROOT, capture_output=True,
                         text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout.strip().splitlines()[-1])
    assert out["action"] == "BLOCKED" and "entries on hold" in out["reason"] and out["positions"] == []


def test_a_restart_does_not_remove_the_hold(tmp_path):
    t, _ = _cleared_and_held(tmp_path)
    for _ in range(3):   # new process-equivalent instances, each reading state from disk
        again = PaperTrader(PaperSettings(mode="experimental", risk=t.risk.limits), os.path.dirname(t.ledger_path),
                            data_fn=lambda *a: None, now_fn=lambda: NOW)
        assert again._hold_block() and _blocked_by_hold(again)
    assert global_entry_hold(t.risk.limits.kill_switch_file)


def test_reset_or_recreating_an_account_cannot_remove_the_hold(tmp_path):
    t, _ = _cleared_and_held(tmp_path)
    t.reset(500.0)
    assert _blocked_by_hold(t)
    moved = quarantine_ledger(os.path.dirname(t.ledger_path))   # the account's ledger is moved aside ...
    assert moved
    recreated = PaperTrader(PaperSettings(mode="experimental", risk=t.risk.limits), os.path.dirname(t.ledger_path),
                            data_fn=lambda *a: None, now_fn=lambda: NOW)   # ... and the account starts again
    assert "entry_hold" not in recreated.ledger and _blocked_by_hold(recreated)


@pytest.mark.parametrize("content", [b"{not json", b"[1, 2]", b"", None])
def test_an_unreadable_global_hold_counts_as_active(tmp_path, content):
    t = _account(tmp_path, "acct2", "experimental")
    path = entry_hold_path(t.risk.limits.kill_switch_file)
    if content is None:
        os.makedirs(path)                                   # something unreadable is in the way
    else:
        with open(path, "wb") as f:
            f.write(content)
    assert global_entry_hold(t.risk.limits.kill_switch_file) is not None
    assert _blocked_by_hold(t)


def test_a_failed_release_leaves_every_account_blocked(tmp_path, monkeypatch):
    t, events = _cleared_and_held(tmp_path)
    later = _account(tmp_path, "later", "approved")
    monkeypatch.setattr(safety_halt_module, "_remove_global_hold", lambda path: None)   # removal silently fails
    res = release_entry_hold(HOLD_RELEASE_PHRASE, {"experimental": t}, t.risk, events, now_fn=lambda: NOW)
    assert not res.cleared and "still present" in res.problems[0]
    assert _events(events)[-1]["action"] == "ENTRY_HOLD_RELEASE_FAILED"
    assert _blocked_by_hold(t) and _blocked_by_hold(later)


def test_an_interrupted_release_leaves_every_account_blocked(tmp_path, monkeypatch):
    t, events = _cleared_and_held(tmp_path)
    later = _account(tmp_path, "later", "experimental")

    def crash(path):
        raise OSError("interrupted")
    monkeypatch.setattr(safety_halt_module, "_remove_global_hold", crash)
    with pytest.raises(OSError):
        release_entry_hold(HOLD_RELEASE_PHRASE, {"experimental": t}, t.risk, events, now_fn=lambda: NOW)
    # the per-ledger record was already removed, but the global hold was not: still blocked everywhere
    assert "entry_hold" not in json.load(open(t.ledger_path, encoding="utf-8"))
    assert _blocked_by_hold(t) and _blocked_by_hold(later)
    assert _events(events)[-1]["action"] == "ENTRY_HOLD_RELEASING"


def test_release_permits_entries_only_after_every_account_passes(tmp_path):
    t, events = _cleared_and_held(tmp_path)
    late = _account(tmp_path, "late", "approved")
    late.save()                                             # created after the clear, never stepped
    res = release_entry_hold(HOLD_RELEASE_PHRASE, {"experimental": t, "approved": late}, t.risk, events,
                             now_fn=lambda: NOW)
    assert not res.cleared and any(p.startswith("approved account") and "no completed step" in p
                                   for p in res.problems)
    assert _blocked_by_hold(t) and _blocked_by_hold(late) and global_entry_hold(t.risk.limits.kill_switch_file)
    late_ready = _ready(tmp_path, name="late", mode="approved")   # now with a recent step and a fresh price
    res = release_entry_hold(HOLD_RELEASE_PHRASE, {"experimental": t, "approved": late_ready}, t.risk, events,
                             now_fn=lambda: NOW)
    assert res.cleared, res.problems
    assert global_entry_hold(t.risk.limits.kill_switch_file) is None
    assert [e["action"] for e in _events(events)][-2:] == ["ENTRY_HOLD_RELEASING", "ENTRY_HOLD_RELEASED"]
    for acct in (t, late_ready):
        acct.reload()
        assert not acct._hold_block()


def test_release_is_refused_when_no_hold_is_active(tmp_path):
    t = _ready(tmp_path)
    events = os.path.join(str(tmp_path), "safety_events.jsonl")
    res = release_entry_hold(HOLD_RELEASE_PHRASE, {"experimental": t}, t.risk, events, now_fn=lambda: NOW)
    assert not res.cleared and "no entry hold is active" in res.problems


def test_post_release_policy_new_accounts_follow_normal_rules(tmp_path):
    t, events = _cleared_and_held(tmp_path)
    assert release_entry_hold(HOLD_RELEASE_PHRASE, {"experimental": t}, t.risk, events, now_fn=lambda: NOW).cleared
    after = _account(tmp_path, "after-release", "experimental")
    assert not after._hold_block()
    out = after._buy("ZZZ", pd.Series(_ROW), 100.0)
    assert out["action"] == "BUY", out   # normal entry rules apply: no hold once the guarded release succeeded


def test_global_hold_blocks_a_new_account_in_the_step_path(tmp_path):
    m = MultiMarket(pairs=("AAA", "BBB", "CCC"))
    kw = dict(risk_per_trade=0.005, max_position_pct=0.15, max_exposure_pct=0.6, max_open_positions=3)
    (tmp_path / "ctl").mkdir()
    control = multi_trader(tmp_path / "ctl" / "acct", m, limits(tmp_path / "ctl", **kw))   # separate kill switch
    held_limits = limits(tmp_path, **kw)
    with open(entry_hold_path(held_limits.kill_switch_file), "w", encoding="utf-8") as f:
        json.dump({"since": NOW.isoformat(), "reason": "global test hold"}, f)
    created_later = multi_trader(tmp_path / "created-later", m, held_limits)   # a brand-new ledger
    buys_control = buys_held = held_blocks = 0
    for _ in range(300):
        buys_control += sum(d["action"] == "BUY" for d in control.step(m.pairs))
        for d in created_later.step(m.pairs):
            buys_held += d["action"] == "BUY"
            held_blocks += d["action"] == "BLOCKED" and "global test hold" in d["reason"]
        m.i += 1
    assert buys_control > 0, "the window must contain entries"
    assert buys_held == 0 and held_blocks > 0
    assert "entry_hold" not in created_later.ledger and created_later.reconcile() == []


def test_the_hold_is_scoped_to_accounts_sharing_the_kill_switch(tmp_path):
    _cleared_and_held(tmp_path)
    elsewhere = tmp_path / "forward-deployment"
    lim = RiskLimits(kill_switch_file=str(elsewhere / "KILL_SWITCH"), max_position_pct=1.0, max_exposure_pct=1.0)
    other = PaperTrader(PaperSettings(mode="experimental", risk=lim), str(elsewhere / "paper"),
                        data_fn=lambda *a: None, now_fn=lambda: NOW)
    assert not other._hold_block(), "a separate kill-switch scope (e.g. a forward deployment) is not affected"
