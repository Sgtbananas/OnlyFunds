"""Streamlit integration test: runs main.py headless with a fake exchange (no network)."""
import json
import logging
import os
from logging.handlers import RotatingFileHandler

import pytest
import requests
from streamlit.testing.v1 import AppTest

from core import coinex_client as cx
from core import core_data, dashboard
from tests.synthetic import synthetic_ohlcv

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main.py")

MKT = lambda m, base: cx.MarketInfo(m, base, "USDT", 6, 2, 0.0001, 0.002, 0.002, "online", True)
MARKETS = {"BTCUSDT": MKT("BTCUSDT", "BTC"), "ETHUSDT": MKT("ETHUSDT", "ETH"), "SOLUSDT": MKT("SOLUSDT", "SOL")}
DATA = {p: synthetic_ohlcv(1200, seed=i + 1, start=100 * (i + 1)) for i, p in enumerate(MARKETS)}


class FakeExchange:
    """In-process stand-in for an active venue; nothing here touches a network."""
    has_credentials = False

    def get_markets(self, refresh=False, ttl=600):
        return MARKETS

    def get_tickers(self, markets=None):
        return [{"market": m, "value": str(1000 - i)} for i, m in enumerate(MARKETS)]

    def get_ticker(self, m):
        return {"market": m, "last": str(DATA[m]["Close"].iloc[-1])}

    def get_klines(self, m, interval="5m", limit=500, **k):
        return DATA[m].tail(limit).reset_index(drop=True)


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OF2_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("OF2_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(requests.Session, "request",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used in UI test")))
    monkeypatch.setattr(core_data, "_client", FakeExchange())
    yield tmp_path


def run_app():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def button(at, label):
    for b in at.button:
        if b.label.startswith(label):
            return b
    raise AssertionError(f"button {label!r} not found; have {[b.label for b in at.button]}")


def test_app_starts_and_shows_market(app_env):
    at = run_app()
    assert at.title[0].value.startswith("📈 OnlyFunds 2")
    assert any("Paper trading only" in s.value for s in at.sidebar.success)
    labels = [m.label for m in at.metric]
    assert {"Last close", "Signal", "Regime", "Decision"} <= set(labels)
    assert not at.error, [e.value for e in at.error]


def test_refresh_buttons_clear_their_caches(app_env):
    # measured 7 Dec 2026: both buttons called .clear() on the uncached wrapper and replaced the page with an error
    at = run_app()
    for label in ("🔄 Refresh pair list", "Refresh market data"):
        button(at, label).click().run()
        assert not at.exception, (label, [e.value for e in at.exception])
        assert {"Last close", "Signal"} <= {m.label for m in at.metric}


def test_research_tab_shows_outputs_and_says_when_missing(app_env):
    at = run_app()
    assert any("No output found for 'Shadow tracking'" in i.value for i in at.info)
    state = app_env / "state"
    (state / "shadow").mkdir(parents=True, exist_ok=True)
    (state / "shadow" / "HEALTH_LATEST.md").write_text(
        "# OF2 shadow health: OK\n\nChecked 2026-12-07T00:30:10+00:00; tracker exit 0\n\n## Open issues\n\n- none\n",
        encoding="utf-8")
    (state / "research_auto" / "reports").mkdir(parents=True)
    (state / "research_auto" / "reports" / "cycle_2026-12-07.md").write_text("- Trials counted so far: 12\n", encoding="utf-8")
    at = run_app()
    assert any("Shadow tracker health: **OK**" in s.value for s in at.success)
    assert any("Automated research unavailable" in e.value for e in at.error)   # malformed report is said, not hidden
    assert not any("No output found for 'Shadow tracking'" in i.value for i in at.info)


def test_research_tab_shows_shortlist_against_usdt_and_btc(app_env):
    at = run_app()
    assert any("No output found for 'Shortlist against USDT and BTC'" in i.value for i in at.info)
    folder = app_env / "state" / "research_shortlist"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SHORTLIST_LATEST.json").write_text("{broken", encoding="utf-8")
    at = run_app()
    assert any("Shortlist against USDT and BTC unavailable" in e.value for e in at.error)


def shortlist_doc(btc_val=466.0):
    def w(roi, btc):
        return {"strategy": {"roi_pct": roi, "max_dd_pct": 5.0}, "usdt": {"roi_pct": 0.0, "max_dd_pct": 0.0},
                "btc": {"roi_pct": btc, "max_dd_pct": 26.0}, "btc_same_exposure": {"roi_pct": 1.0}}
    result = {"trial_id": "EXP-000235", "spec": {"family": "rs_exits"}, "avg_exposure_pct": 4.4,
              "holdout_return_pct": 15.2, "usdt_full_period_pct": 0.0, "beats_usdt": True,
              "verdict": "step 1 passed; does not beat BTC", "windows": {"DEV": w(8.0, 120.0), "VAL": w(12.0, btc_val)}}
    return {"generated": "2026-12-07T10:00:00+00:00", "usdt_apy": 0.0, "results": [result], "passed_usdt": 1,
            "passed_both": 0}


def test_research_tab_draws_shortlist_chart_or_says_why_not(app_env):
    folder = app_env / "state" / "research_shortlist"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SHORTLIST_LATEST.json").write_text(json.dumps(shortlist_doc()), encoding="utf-8")
    at = run_app()
    charts = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
    shortlist = [c for c in charts if "against holding USDT and BTC" in json.dumps(c.get("layout", {}).get("title"))]
    assert len(shortlist) == 1
    assert {t["name"] for t in shortlist[0]["data"]} == {"trial", "USDT", "BTC buy-and-hold"}
    assert any("holdout coins" in c.value for c in at.caption)
    assert not any("Shortlist chart not drawn" in w.value for w in at.warning)
    (folder / "SHORTLIST_LATEST.json").write_text(json.dumps(shortlist_doc(btc_val="466")), encoding="utf-8")
    at = run_app()
    assert any("Shortlist chart not drawn" in w.value and "windows.VAL.btc.roi_pct is not a number" in w.value
               for w in at.warning)
    assert any("Step 1 (beat holding USDT)" in i.value for i in at.info)    # the summary and table still show


def test_backtest_from_ui(app_env):
    at = run_app()
    button(at, "▶ Run backtest").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any(m.label == "Win rate" for m in at.metric)
    assert os.path.exists(os.path.join(app_env, "state", "backtest_results.json"))


def _break_equity_chart(monkeypatch):
    """Give the real chart builder a bad time, as a damaged equity record would."""
    real = dashboard.equity_chart

    def broken(equity, *args, **kwargs):
        equity = equity.assign(time=["not-a-timestamp"] + [str(t) for t in equity["time"].iloc[1:]])
        return real(equity, *args, **kwargs)

    monkeypatch.setattr(dashboard, "equity_chart", broken)


def test_backtest_chart_failure_is_shown_and_logged_and_results_kept(app_env, monkeypatch, caplog):
    _break_equity_chart(monkeypatch)
    at = run_app()
    button(at, "▶ Run backtest").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert [e.value for e in at.error if "Equity chart for BTCUSDT cannot be drawn" in e.value
            and "rows [0]" in e.value], [e.value for e in at.error]
    assert not any("Backtest failed" in e.value for e in at.error)
    assert "Equity chart for BTCUSDT cannot be drawn" in caplog.text
    assert any(m.value == "### Summary" for m in at.markdown)
    with open(os.path.join(app_env, "state", "backtest_results.json"), encoding="utf-8") as f:
        assert [r["pair"] for r in json.load(f)["results"]] == ["BTCUSDT"]


def test_paper_chart_failure_is_shown_and_logged_and_tab_still_renders(app_env, monkeypatch, caplog):
    _break_equity_chart(monkeypatch)
    at = run_app()
    button(at, "▶ Run one step now").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert [e.value for e in at.error if "Paper equity chart cannot be drawn" in e.value
            and "rows [0]" in e.value], [e.value for e in at.error]
    assert "Paper equity chart cannot be drawn" in caplog.text
    assert any(m.value == "**Open positions**" for m in at.markdown)


def test_paper_step_from_ui(app_env):
    at = run_app()
    button(at, "▶ Run one step now").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert os.path.exists(os.path.join(app_env, "state", "paper", "paper_ledger.json"))
    assert any(m.label == "Equity" for m in at.metric)


def test_status_controls(app_env):
    at = run_app()
    button(at, "Reconcile paper ledger").click().run()
    assert any("Ledger consistent" in s.value for s in at.success)
    assert not any(b.label.startswith("Test CoinEx") for b in at.button)
    assert any("Active exchange: **none**" in m.value for m in at.markdown)
    for cb in at.checkbox:
        if cb.label == "Confirm emergency stop":
            cb.check()
    at.run()
    button(at, "🛑 Emergency stop").click().run()
    assert os.path.exists(os.path.join(app_env, "state", "KILL_SWITCH"))
    # S1a: clearing is guarded (typed phrase + safety checks); see test_kill_switch_clearing_is_guarded_in_ui.
    # Clearing needs recorded evidence of a recent step with fresh prices, so run one step first (entries stay
    # blocked by the kill switch).
    button(at, "▶ Run one step now").click().run()
    at.run()   # the guarded clearing panel is shown once the page sees the active switch
    at.text_input(key="ks_phrase").input("RESUME TRADING").run()
    button(at, "Clear kill switch").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not os.path.exists(os.path.join(app_env, "state", "KILL_SWITCH"))


def test_optimisation_and_ml_from_ui(app_env):
    at = run_app()
    button(at, "Run optimisation").click().run()
    assert not at.exception, [e.value for e in at.exception]
    button(at, "Train ML filter").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert os.path.exists(os.path.join(app_env, "state", "ml_filter.pkl"))


def test_corrupt_ledger_does_not_take_down_other_tabs(app_env):
    paper = app_env / "state" / "paper"
    paper.mkdir(parents=True)
    (paper / "paper_ledger.json").write_text("{broken")
    at = run_app()
    assert any("cannot be read" in e.value for e in at.error)
    assert any(b.label.startswith("Reconcile paper ledger") for b in at.button), "status tab must still render"
    assert (paper / "paper_ledger.json").exists()


def test_backtest_shows_new_metrics(app_env):
    at = run_app()
    button(at, "▶ Run backtest").click().run()
    labels = {m.label for m in at.metric}
    assert {"Expectancy / trade", "Trades / day", "Sortino"} <= labels


# ---------------------------------------------------------------- Batch 1: approval controls and safety
def test_paper_defaults_to_validated_account(app_env):
    at = run_app()
    assert any("NOT APPROVED" in w.value for w in at.sidebar.warning), "validation status shown next to selector"
    assert any("no new entries will be" in i.value for i in at.info)
    button(at, "▶ Run one step now").click().run()
    assert not at.exception, [e.value for e in at.exception]
    led = json.loads((app_env / "state" / "paper" / "paper_ledger.json").read_text())
    assert led["mode"] == "approved" and not led["trades"] and not led["positions"]
    assert not (app_env / "state" / "paper_experimental").exists()


def test_experimental_account_needs_acknowledgement_and_is_separate(app_env):
    at = run_app()
    at.radio(key="paper_mode").set_value("experimental").run()
    assert any("EXPERIMENTAL PAPER ACCOUNT" in w.value for w in at.warning)
    assert button(at, "▶ Run one step now").disabled, "no experimental step before acknowledgement"
    at.checkbox(key="paper_exp_ack").check().run()
    b = button(at, "▶ Run one step now")
    assert not b.disabled
    b.click().run()
    assert not at.exception, [e.value for e in at.exception]
    led = json.loads((app_env / "state" / "paper_experimental" / "paper_ledger.json").read_text())
    assert led["mode"] == "experimental"
    assert all(d["mode"] == "experimental" for d in led["decisions"])
    assert not (app_env / "state" / "paper" / "paper_ledger.json").exists()


def test_emergency_stop_closes_both_accounts_at_fresh_price(app_env):
    from core.paper_trader import PaperSettings, PaperTrader
    from core.positions import Position
    from core.risk_manager import RiskLimits
    d = app_env / "state" / "paper_experimental"
    t = PaperTrader(PaperSettings(mode="experimental", risk=RiskLimits(kill_switch_file="")), str(d),
                    data_fn=lambda *a: None)
    px = float(DATA["BTCUSDT"]["Close"].iloc[-1])
    pos = Position(pair="BTCUSDT", qty=0.1, entry_price=px, entry_time="2025-01-01T00:00:00+00:00", entry_fee=0.0,
                   atr_at_entry=px * 0.01, stop_loss=px * 0.97, take_profit=px * 1.1)
    t.ledger["cash"] -= pos.cost_basis
    t.ledger["positions"]["BTCUSDT"] = pos.to_dict()
    t.save()
    at = run_app()
    for cb in at.checkbox:
        if cb.label == "Confirm emergency stop":
            cb.check()
    at.run()
    button(at, "🛑 Emergency stop").click().run()
    assert not at.exception, [e.value for e in at.exception]
    led = json.loads((d / "paper_ledger.json").read_text())
    assert not led["positions"]
    assert led["trades"][-1]["price_source"] == "ticker" and led["trades"][-1]["stale_price"] is False
    assert os.path.exists(os.path.join(app_env, "state", "KILL_SWITCH"))


def test_ml_gate_offered_only_when_model_shows_edge(app_env):
    from core.ml_filter import load_bundle
    at = run_app()
    button(at, "Train ML filter").click().run()
    at.run()   # rerun so the page loads the saved model
    bundle = load_bundle(str(app_env / "state" / "ml_filter.pkl"))
    assert bundle is not None
    # v6: the approved (default) account needs an independently verified model, which a fresh training run never
    # is, whatever its own report's ``useful`` says. So the gate is never offered here.
    assert at.checkbox(key="use_ml").disabled


def test_app_log_goes_to_test_folder(app_env):
    run_app()
    files = [os.path.abspath(h.baseFilename) for h in logging.getLogger().handlers
             if isinstance(h, RotatingFileHandler)]
    project_logs = os.path.abspath(os.path.join(os.path.dirname(APP), "logs"))
    assert files, "the app should have installed its log handler"
    assert all(not f.startswith(project_logs + os.sep) for f in files), files


# ---------------------------------------------------------------- S1a: safety controls in the UI
CONFIG_YAML = os.path.join(os.path.dirname(APP), "config", "config.yaml")


def _sha(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def test_save_defaults_removed_and_only_pairs_are_saved(app_env):
    before = _sha(CONFIG_YAML)
    at = run_app()
    labels = [b.label for b in at.sidebar.button]
    assert not any("Save as defaults" in lbl for lbl in labels), labels
    button(at, "💾 Save my pair selection").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Pair selection saved" in s.value for s in at.sidebar.success)
    saved = json.loads((app_env / "state" / "user_settings.json").read_text())
    assert set(saved) == {"pairs"} and saved["pairs"]
    assert _sha(CONFIG_YAML) == before, "the frozen config must never be written by the app"
    at2 = run_app()   # the saved selection is the next session's default
    assert at2.sidebar.multiselect[0].value == saved["pairs"]


def test_max_open_positions_input_is_capped_at_three(app_env):
    at = run_app()
    box = [n for n in at.number_input if n.label == "Max open positions"]
    assert box and box[0].max == 3 and box[0].value <= 3


def _engage_and_open_clear_panel(app_env):
    at = run_app()
    for cb in at.checkbox:
        if cb.label == "Confirm emergency stop":
            cb.check()
    at.run()
    button(at, "🛑 Emergency stop").click().run()
    assert os.path.exists(os.path.join(app_env, "state", "KILL_SWITCH"))
    at.run()
    return at


def test_kill_switch_clearing_is_guarded_in_ui(app_env):
    ks = os.path.join(app_env, "state", "KILL_SWITCH")
    at = _engage_and_open_clear_panel(app_env)
    assert any("Kill switch: 🛑 ACTIVE" in e.value for e in at.error)
    assert any("new entries BLOCKED" in w.value and "kill switch active" in w.value for w in at.warning)
    # no step has ever been recorded for this account: even the right phrase is refused (fail-closed freshness)
    at.text_input(key="ks_phrase").input("RESUME TRADING").run()
    button(at, "Clear kill switch").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert os.path.exists(ks)
    assert any("Kill switch NOT cleared" in e.value and "no completed step recorded" in e.value for e in at.error)
    # one step records fresh prices (entries stay blocked by the kill switch)
    button(at, "▶ Run one step now").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert os.path.exists(ks)
    # wrong phrase: refused, still active, no success and no "resumed" claim anywhere
    at.text_input(key="ks_phrase").input("resume").run()
    button(at, "Clear kill switch").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert os.path.exists(ks)
    assert any("Kill switch NOT cleared" in e.value and "phrase" in e.value for e in at.error)
    assert not any("cleared" in s.value.lower() for s in at.success)
    page = " ".join(x.value for x in list(at.success) + list(at.info) + list(at.markdown))
    assert "resumed" not in page.replace("NOT resumed", "")
    events = [json.loads(x) for x in (app_env / "state" / "safety_events.jsonl").read_text().splitlines()]
    assert events[-1]["action"] == "KILL_SWITCH_CLEAR_REFUSED"
    # correct phrase with every check passing: cleared, verified, auto-run off, and still no "resumed" claim
    at.text_input(key="ks_phrase").input("RESUME TRADING").run()
    button(at, "Clear kill switch").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not os.path.exists(ks)
    msg = [s.value for s in at.success if "Kill switch cleared" in s.value]
    assert msg and "has NOT resumed" in msg[0] and "on hold" in msg[0]
    assert at.session_state["paper_auto"] is False
    events = [json.loads(x) for x in (app_env / "state" / "safety_events.jsonl").read_text().splitlines()]
    assert events[-1]["action"] == "KILL_SWITCH_CLEARED"
    led = json.loads((app_env / "state" / "paper" / "paper_ledger.json").read_text())
    assert led["entry_hold"], "clearing puts new entries on hold in the ledger (every process sees it)"
    assert (app_env / "state" / "ENTRY_HOLD.json").exists(), "and records the global hold for every account"
    assert any("new entries BLOCKED" in w.value and "entries on hold" in w.value for w in at.warning)
    # resuming entries is a separate guarded action: wrong phrase refused, right phrase lifts the hold
    at.text_input(key="hold_phrase").input("go").run()
    button(at, "Resume new entries").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Entries NOT resumed" in e.value for e in at.error)
    assert json.loads((app_env / "state" / "paper" / "paper_ledger.json").read_text())["entry_hold"]
    at.text_input(key="hold_phrase").input("RESUME ENTRIES").run()
    button(at, "Resume new entries").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert "entry_hold" not in json.loads((app_env / "state" / "paper" / "paper_ledger.json").read_text())
    assert not (app_env / "state" / "ENTRY_HOLD.json").exists(), "the global hold is removed only by the release"
    assert any("Entry hold lifted" in s.value for s in at.success)


def test_kill_switch_not_cleared_in_ui_while_a_position_is_open(app_env):
    from core.paper_trader import PaperSettings, PaperTrader
    from core.positions import Position
    from core.risk_manager import RiskLimits
    ks = os.path.join(app_env, "state", "KILL_SWITCH")
    os.makedirs(os.path.dirname(ks), exist_ok=True)
    with open(ks, "w", encoding="utf-8") as f:
        f.write("manual emergency stop from UI")
    d = app_env / "state" / "paper_experimental"
    t = PaperTrader(PaperSettings(mode="experimental", risk=RiskLimits(kill_switch_file="")), str(d),
                    data_fn=lambda *a: None)
    px = float(DATA["BTCUSDT"]["Close"].iloc[-1])
    pos = Position(pair="BTCUSDT", qty=0.1, entry_price=px, entry_time="2025-01-01T00:00:00+00:00", entry_fee=0.0,
                   atr_at_entry=px * 0.01, stop_loss=px * 0.97, take_profit=px * 1.1)
    t.ledger["cash"] -= pos.cost_basis
    t.ledger["positions"]["BTCUSDT"] = pos.to_dict()
    t.save()
    at = run_app()
    at.text_input(key="ks_phrase").input("RESUME TRADING").run()
    button(at, "Clear kill switch").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert os.path.exists(ks)
    assert any("Kill switch NOT cleared" in e.value and "open position" in e.value for e in at.error)
    assert not any("Kill switch cleared" in s.value for s in at.success)
