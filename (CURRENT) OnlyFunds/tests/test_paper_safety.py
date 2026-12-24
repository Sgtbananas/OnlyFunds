"""Batch 1 regression tests: paper-path safety.

1. Open positions are managed even when their pair is no longer selected (audit defect P0-1).
2. Missing or stale prices: flagged, entries blocked, no exit at an untrusted price, conservative drawdown,
   emergency stop at a fresh price.
3. Strategy approval: validated-only by default, experimental mode separate and labelled.

All offline: simulated clock, synthetic candles, network blocked, temporary state folders.
"""
import json
import math
import os
from datetime import timedelta

import pandas as pd
import pytest

from core.paper_trader import LedgerModeMismatch, PaperSettings, PaperTrader, new_ledger
from core.positions import Position
from core.risk_manager import RiskLimits
from core.selection import Approval, Selection, StrategySelector
from core.strategy_approval import (APPROVED, EXPERIMENTAL, ApprovalGate, paper_state_dir, strategy_status,
                                    v1_test_results)
from core.trade_execution import LIVE_TRADING_LOCKED, PaperExecutor
from tests.synthetic import synthetic_ohlcv
from tests.test_cli import fake_exchange  # noqa: F401  (fixture)
from tests.test_paper_trader import Market, no_network  # noqa: F401  (fixture)

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRICE_COLS = ["Open", "High", "Low", "Close"]


def settings(tmp_path, mode=EXPERIMENTAL, **risk):
    lim = dict(kill_switch_file=os.path.join(str(tmp_path), "KS"), max_drawdown_pct=0.5, max_daily_loss_pct=0.5,
               max_cost_to_risk=10.0)  # mechanics on 5m data: cost filter off
    lim.update(risk)
    return PaperSettings(interval="5m", lookback=400, risk=RiskLimits(**lim), mode=mode)


def trader(state_dir, m, mode=EXPERIMENTAL, data_fn=None, price_fn="market", now_fn=None, entry_gate=None,
           **risk):
    s = settings(state_dir, mode, **risk)
    return PaperTrader(s, str(state_dir), data_fn=data_fn or m.klines,
                       price_fn=m.price if price_fn == "market" else price_fn,
                       executor=PaperExecutor(s.fee_rate, s.slippage_pct), now_fn=now_fn or m.now,
                       entry_gate=entry_gate)


def inject(t, pair, price, stop_frac=0.97, tp_frac=1.5, notional=100.0):
    """Put an open position into the ledger as if it had been bought at ``price`` just now."""
    qty = notional / price
    pos = Position(pair=pair, qty=qty, entry_price=price, entry_time=t.now_fn().isoformat(), entry_fee=0.0,
                   atr_at_entry=price * 0.01, stop_loss=price * stop_frac, take_profit=price * tp_frac)
    t.ledger["cash"] -= pos.cost_basis
    t.ledger["positions"][pair] = pos.to_dict()
    t.ledger["last_prices"][pair] = price
    t.ledger["price_info"][pair] = {"time": t.now_fn().isoformat(), "source": "test"}
    t.save()
    return pos


def actions(decisions, pair=None, action=None):
    return [d for d in decisions if (pair is None or d["pair"] == pair) and (action is None or d["action"] == action)]


def run(t, m, steps, pairs):
    out = []
    for _ in range(steps):
        out += t.step(list(pairs))
        m.i += 1
    return out


class GapMarket(Market):
    """Synthetic candles with every price from bar ``gap_at`` onwards cut by ``factor`` (a gap down)."""

    def __init__(self, gap_at, factor=0.8, **kw):
        super().__init__(**kw)
        self.df.loc[gap_at:, PRICE_COLS] *= factor


# ============================================================ 1. abandoned positions (P0-1)
def test_deselected_position_still_stopped_out(tmp_path):
    m = GapMarket(gap_at=410)
    t = trader(tmp_path, m)
    entry = m.price("SYN")
    pos = inject(t, "SYN", entry)
    out = run(t, m, 30, pairs=[])   # SYN is no longer selected
    sells = actions(out, "SYN", "SELL")
    assert len(sells) == 1 and sells[0]["reason"] in ("stop_loss", "trailing_stop")
    assert "SYN" not in t.ledger["positions"]
    assert t.ledger["trades"][0]["exit_price"] < pos.stop_loss    # gapped through the stop, filled at the gap
    assert t.metrics()["equity"] < 1000 - 0.15 * 100               # the ~20% loss on 100 USDT is now visible
    holds = actions(out, "SYN", "HOLD")
    assert holds and all("not selected" in d["reason"] for d in holds)
    assert t.reconcile() == []


def test_deselected_position_take_profit_and_no_reentry(tmp_path):
    m = Market()
    t = trader(tmp_path, m)
    entry = m.price("SYN")
    inject(t, "SYN", entry, stop_frac=0.5, tp_frac=1.002)   # take-profit just above entry
    out = run(t, m, 200, pairs=[])
    assert [d["reason"] for d in actions(out, "SYN", "SELL")] == ["take_profit"]
    assert not actions(out, "SYN", "BUY"), "a deselected pair must never be re-entered"
    assert not t.ledger["positions"]


def test_selected_and_deselected_positions_both_managed(tmp_path):
    m = GapMarket(gap_at=410)
    t = trader(tmp_path, m)
    px = m.price("SYN")
    inject(t, "SYN", px)
    inject(t, "OTHER", px)          # same candles under another name
    out = run(t, m, 30, pairs=["OTHER"])
    assert len(actions(out, "SYN", "SELL")) == 1 and len(actions(out, "OTHER", "SELL")) == 1


@pytest.mark.skipif(not os.path.exists(os.path.join(APP_ROOT, "data", "historical", "binance", "BTCUSDT_1h.csv")),
                    reason="stored Binance history not present (untracked data)")
def test_audit_reproduction_march_2020(tmp_path):
    """The exact audit scenario: BTC position, 3% stop, deselected, 12 March 2020 crash. It used to stay open."""
    df = pd.read_csv(os.path.join(APP_ROOT, "data", "historical", "binance", "BTCUSDT_1h.csv"))
    df["timestamp"] = pd.to_datetime(df["created_at"], unit="ms", utc=True)
    df = df[(df.timestamp >= "2020-03-01") & (df.timestamp < "2020-03-20")].reset_index(drop=True)
    clock = {"i": 300}
    now = lambda: df["timestamp"].iloc[clock["i"]].to_pydatetime() + timedelta(minutes=1)  # noqa: E731
    s = PaperSettings(interval="1h", risk=RiskLimits(kill_switch_file=str(tmp_path / "KILL")))
    t = PaperTrader(s, str(tmp_path), data_fn=lambda p, i, n: df.iloc[:clock["i"] + 1].tail(n).reset_index(drop=True),
                    price_fn=lambda p: float(df["Close"].iloc[clock["i"]]), executor=PaperExecutor(), now_fn=now)
    px = float(df["Close"].iloc[300])
    pos = inject(t, "BTCUSDT", px, stop_frac=0.97, tp_frac=1.10, notional=0.01 * px)
    for i in range(301, len(df)):
        clock["i"] = i
        t.step([])
    assert "BTCUSDT" not in t.ledger["positions"]
    tr = t.ledger["trades"][0]
    assert tr["exit_reason"] in ("stop_loss", "trailing_stop")
    assert tr["exit_price"] <= pos.stop_loss
    assert t.metrics()["equity"] < 1000.0


# ============================================================ 2. stale / missing prices
def test_unpriced_position_blocks_all_entries_until_price_returns(tmp_path):
    m_ctl = Market()
    control = trader(tmp_path / "control", m_ctl)
    assert actions(run(control, m_ctl, 600, ["SYN"]), "SYN", "BUY"), "control: this window has entries"

    m = Market()
    feed = {"down": True}

    def klines(pair, iv, n):
        if pair == "HELD" and feed["down"]:
            raise ConnectionError("exchange down")
        return m.klines(pair, iv, n)

    def price(pair):
        if pair == "HELD" and feed["down"]:
            raise ConnectionError("exchange down")
        return m.price(pair)

    t = trader(tmp_path / "t", m, data_fn=klines, price_fn=price)
    inject(t, "HELD", m.price("SYN"), stop_frac=0.5)
    out = run(t, m, 600, ["SYN"])
    assert not actions(out, "SYN", "BUY")
    blocked = actions(out, "SYN", "BLOCKED")
    assert blocked and all("without a fresh price: HELD" in d["reason"] for d in blocked)
    unpriced = actions(out, "HELD", "UNPRICED")
    assert len(unpriced) == 1, "alert once when the price goes missing, not every step"
    assert "exchange down" in unpriced[0]["reason"]
    assert set(t.ledger["unpriced"]) == {"HELD"}
    met = t.metrics()
    assert met["equity_reliable"] is False and met["unpriced_positions"] == ["HELD"]
    assert met["price_age_s"]["HELD"] > 600 * 300 - 1   # 600 five-minute steps without a fresh price
    assert all(h["reliable"] is False for h in t.ledger["equity_history"])

    feed["down"] = False
    out = t.step(["SYN"])
    assert len(actions(out, "HELD", "PRICED")) == 1
    assert t.ledger["unpriced"] == {} and t.metrics()["equity_reliable"] is True


def test_candles_down_but_live_price_still_checks_stop(tmp_path):
    m = Market()
    entry = m.price("SYN")
    live = {"px": entry}

    def klines(pair, iv, n):
        raise ConnectionError("kline endpoint down")

    t = trader(tmp_path, m, data_fn=klines, price_fn=lambda p: live["px"])
    inject(t, "SYN", entry)
    out = t.step([])
    assert actions(out, "SYN", "HOLD") and "checked against the live price" in out[0]["reason"]
    assert not t.ledger["unpriced"]
    live["px"] = entry * 0.95                       # below the 3% stop
    out = t.step([])
    assert [d["reason"] for d in actions(out, "SYN", "SELL")] == ["stop_loss"]


def test_stale_candles_without_live_feed_never_exit_at_stale_price(tmp_path):
    m = Market()
    close = float(m.df["Close"].iloc[m.i])
    late = lambda: m.now() + timedelta(hours=1)    # noqa: E731  12 intervals behind: stale
    t = trader(tmp_path, m, price_fn=None, now_fn=late)
    # Entered after the last candle, stop above the stale close: the old code sold at that stale close.
    inject(t, "SYN", close * 1.05, stop_frac=1.01 / 1.05)
    out = t.step(["SYN"])
    assert not actions(out, "SYN", "SELL")
    assert actions(out, "SYN", "UNPRICED") and "latest candle is stale" in out[-1]["reason"]
    assert "SYN" in t.ledger["positions"] and "SYN" in t.ledger["unpriced"]


def test_drawdown_halt_values_unpriced_position_at_stop(tmp_path):
    def down(*a):
        raise ConnectionError("exchange down")

    m = Market()
    t = trader(tmp_path, m, data_fn=down, price_fn=down, max_drawdown_pct=0.05)
    inject(t, "SYN", m.price("SYN"), stop_frac=0.90, notional=900.0)   # stop-out would lose 9% of equity
    assert t.equity() == pytest.approx(1000.0)                          # the frozen mark shows no loss
    out = t.step([])
    assert actions(out, "*", "HALT"), "a frozen price must not hide a loss beyond the drawdown limit"
    assert t.risk.kill_switch_active()
    assert t.ledger["peak_equity"] == pytest.approx(1000.0)
    assert t.metrics()["equity_conservative"] == pytest.approx(1000.0 - 90.0)


def test_drawdown_not_halted_when_priced(tmp_path):
    m = Market()
    t = trader(tmp_path, m, max_drawdown_pct=0.05)
    inject(t, "SYN", m.price("SYN"), stop_frac=0.90, notional=900.0)
    out = t.step([])
    assert not actions(out, "*", "HALT") and not t.risk.kill_switch_active()


def test_stale_mark_never_raises_peak_equity(tmp_path):
    m = Market()
    feed = {"px": None}

    def price(p):
        if feed["px"] is None:
            raise ConnectionError("down")
        return feed["px"]

    def klines(p, iv, n):
        raise ConnectionError("down")

    t = trader(tmp_path, m, data_fn=klines, price_fn=price)
    inject(t, "SYN", m.price("SYN"), stop_frac=0.5)
    t.ledger["last_prices"]["SYN"] *= 2       # an inflated stale mark
    t.step([])
    assert t.ledger["peak_equity"] == pytest.approx(1000.0)


@pytest.mark.parametrize("bad", [ConnectionError("ticker down"), float("nan"), 0.0])
def test_no_entry_without_fresh_ticker(tmp_path, bad):
    m = Market()

    def price(p):
        if isinstance(bad, Exception):
            raise bad
        return bad

    t = trader(tmp_path, m, price_fn=price)
    out = run(t, m, 600, ["SYN"])
    assert not actions(out, action="BUY")
    stale = actions(out, "SYN", "DATA_STALE")
    assert stale and all("no fresh ticker" in d["reason"] for d in stale)
    assert all(math.isfinite(v) and v > 0 for v in t.ledger["last_prices"].values())


def test_emergency_stop_uses_fresh_price(tmp_path):
    m = Market()
    entry = m.price("SYN")
    t = trader(tmp_path, m, price_fn=lambda p: entry * 0.9)
    inject(t, "SYN", entry)                         # last known price = entry (now stale)
    out = t.emergency_stop("test")
    tr = t.ledger["trades"][-1]
    assert out[0]["action"] == "SELL" and tr["price_source"] == "ticker" and tr["stale_price"] is False
    assert tr["exit_price"] == pytest.approx(entry * 0.9 * (1 - t.settings.stop_slippage_pct))
    assert t.risk.kill_switch_active() and not t.ledger["positions"]


def test_emergency_stop_without_price_closes_and_flags_stale(tmp_path):
    def down(p):
        raise ConnectionError("down")

    m = Market()
    entry = m.price("SYN")
    t = trader(tmp_path, m, price_fn=down)
    inject(t, "SYN", entry)
    t.emergency_stop("test")
    tr = t.ledger["trades"][-1]
    assert not t.ledger["positions"], "an emergency exit is never postponed"
    assert tr["stale_price"] is True and tr["price_source"] == "last_known"
    persisted = json.load(open(t.ledger_path, encoding="utf-8"))
    assert persisted["trades"][-1]["stale_price"] is True and persisted["unpriced"] == {}


# ============================================================ 3. approval controls
def test_default_mode_is_approved_with_approval_gate(tmp_path):
    assert PaperSettings().mode == APPROVED
    t = PaperTrader(PaperSettings(risk=RiskLimits(kill_switch_file="")), str(tmp_path), data_fn=lambda *a: None)
    assert isinstance(t.entry_gate, ApprovalGate)
    assert t.ledger["mode"] == APPROVED


def test_unknown_mode_rejected(tmp_path):
    with pytest.raises(ValueError):
        PaperTrader(PaperSettings(mode="live"), str(tmp_path), data_fn=lambda *a: None)


def test_approved_mode_takes_no_unapproved_entries(tmp_path):
    m = Market()
    gate = ApprovalGate(selector=StrategySelector(approvals=[]))
    t = trader(tmp_path, m, mode=APPROVED, entry_gate=gate)
    out = run(t, m, 600, ["SYN"])
    assert not actions(out, action="BUY")
    rej = actions(out, "SYN", "REJECTED")
    assert rej and all("not approved" in d["reason"] for d in rej)
    assert all(d["mode"] == APPROVED for d in out)


def test_approved_mode_still_manages_open_positions(tmp_path):
    m = GapMarket(gap_at=410)
    t = trader(tmp_path, m, mode=APPROVED, entry_gate=ApprovalGate(selector=StrategySelector(approvals=[])))
    inject(t, "SYN", m.price("SYN"))
    out = run(t, m, 30, ["SYN"])
    assert len(actions(out, "SYN", "SELL")) == 1 and not t.ledger["positions"]


class FakeSelector:
    approvals = ["fake"]

    def __init__(self, strategy):
        self.strategy = strategy

    def select(self, regime):
        return Selection(self.strategy, "approved by test fixture" if self.strategy else "regime uncertain")


def test_approval_gate_rules():
    df = synthetic_ohlcv(400)
    ok, why = ApprovalGate(selector=FakeSelector("trend_following"))("SYN", pd.Series({"strategy": "trend_following"}), df)
    assert ok and "approved" in why
    ok, why = ApprovalGate(selector=FakeSelector("trend_following"))("SYN", pd.Series({"strategy": "mean_reversion"}), df)
    assert not ok and "approved strategy for this regime is 'trend_following'" in why
    ok, why = ApprovalGate(selector=FakeSelector(None))("SYN", pd.Series({"strategy": "trend_following"}), df)
    assert not ok and "regime uncertain" in why


def test_approved_mode_trades_when_strategy_is_approved(tmp_path):
    m = Market()
    s = settings(tmp_path, APPROVED)
    s.strategy = "trend_following"
    t = PaperTrader(s, str(tmp_path), data_fn=m.klines, price_fn=m.price, now_fn=m.now,
                    executor=PaperExecutor(s.fee_rate, s.slippage_pct),
                    entry_gate=ApprovalGate(selector=FakeSelector("trend_following")))
    out = run(t, m, 1500, ["SYN"])
    assert actions(out, "SYN", "BUY"), "the gate must let approved entries through"


def test_experimental_ledger_is_separate_and_labelled(tmp_path):
    a, e = paper_state_dir(str(tmp_path), APPROVED), paper_state_dir(str(tmp_path), EXPERIMENTAL)
    assert a != e and a.endswith("paper") and e.endswith("paper_experimental")
    with pytest.raises(ValueError):
        paper_state_dir(str(tmp_path), "live")
    m = Market()
    t = trader(e, m, mode=EXPERIMENTAL)
    out = run(t, m, 1000, ["SYN"])
    assert actions(out, action="BUY") and t.ledger["trades"]
    assert all(tr["mode"] == EXPERIMENTAL for tr in t.ledger["trades"])
    assert all(d["mode"] == EXPERIMENTAL for d in t.ledger["decisions"])
    saved = json.load(open(os.path.join(e, "paper_ledger.json"), encoding="utf-8"))
    assert saved["mode"] == EXPERIMENTAL
    with pytest.raises(LedgerModeMismatch):        # approved settings can never open experimental results
        trader(e, Market(), mode=APPROVED)
    trader(a, Market(), mode=APPROVED).save()
    with pytest.raises(LedgerModeMismatch):
        trader(a, Market(), mode=EXPERIMENTAL)


@pytest.mark.parametrize("with_history", [True, False])
def test_legacy_ledger_without_mode_is_flagged(tmp_path, with_history):
    led = new_ledger(1000.0)
    led.pop("mode")
    led.pop("price_info")
    led.pop("unpriced")
    if with_history:
        led["trades"] = [{"pair": "SYN", "pnl": 0.0, "client_id": "x"}]
    (tmp_path / "paper_ledger.json").write_text(json.dumps(led))
    t = PaperTrader(PaperSettings(risk=RiskLimits(kill_switch_file="")), str(tmp_path), data_fn=lambda *a: None)
    assert t.ledger["mode"] == APPROVED
    assert t.ledger["pre_gate_history"] is with_history
    assert t.ledger["unpriced"] == {} and t.ledger["price_info"] == {}


def test_v1_report_parsed_from_decision_cost_rows_only():
    res = v1_test_results()
    assert {"auto", "trend_following", "mean_reversion", "stacked"} <= set(res)
    assert res["trend_following"]["fixed"]["trades"] == 266          # not the 822 of the info-only fee row
    assert res["trend_following"]["fixed"]["expectancy_r"] == pytest.approx(-0.200)
    assert all(r["failed_criteria"] for v in res.values() for r in v.values())


def test_strategy_status_text_and_approval_source(tmp_path):
    s = strategy_status("trend_following", approvals=[])
    assert not s.approved and s.label == "NOT APPROVED"
    assert "failed" in s.summary and "-0.200R" in s.summary
    assert strategy_status("unknown_strategy", approvals=[]).summary.startswith("no validation record")
    missing = strategy_status("trend_following", approvals=[], report_path=str(tmp_path / "missing.md"))
    assert not missing.approved          # an unreadable report can never approve anything
    ap = Approval("trend_following", "fixed", None, "plan", "run1", 0.05, 150, regimes=["up"])
    s = strategy_status("trend_following", approvals=[ap])
    assert s.approved and s.label == "APPROVED" and "plan/run1" in s.summary


def test_today_no_strategy_is_approved():
    """The real validation record: nothing has passed, so the default gate admits nothing."""
    gate = ApprovalGate()
    assert not gate.has_approvals
    for name in ("auto", "trend_following", "mean_reversion", "stacked"):
        assert not strategy_status(name).approved


# ============================================================ headless runner
def test_run_paper_defaults_to_validated_account(fake_exchange):  # noqa: F811
    import importlib
    import run_paper
    importlib.reload(run_paper)
    assert run_paper.main(["--pairs", "BTCUSDT", "--steps", "2", "--every", "0"]) == 0
    led = json.loads((fake_exchange / "state" / "paper" / "paper_ledger.json").read_text())
    assert led["mode"] == APPROVED and not led["trades"]
    assert not (fake_exchange / "state" / "paper_experimental").exists()


def test_run_paper_experimental_uses_separate_ledger(fake_exchange):  # noqa: F811
    import importlib
    import run_paper
    importlib.reload(run_paper)
    assert run_paper.main(["--pairs", "BTCUSDT", "--steps", "2", "--every", "0", "--experimental"]) == 0
    led = json.loads((fake_exchange / "state" / "paper_experimental" / "paper_ledger.json").read_text())
    assert led["mode"] == EXPERIMENTAL
    assert not (fake_exchange / "state" / "paper" / "paper_ledger.json").exists()


def test_live_trading_still_locked():
    assert LIVE_TRADING_LOCKED is True
