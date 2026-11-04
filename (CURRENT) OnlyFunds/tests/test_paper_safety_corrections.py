"""Batch 1 corrections (independent review): regression tests.

1. Non-finite market prices are rejected (ticker, bid, ask, candles, stored ledgers, execution).
2. A candle-derived price carries the candle's close time, so an old candle never looks fresh.
3. An exception while managing an open position fails closed (UNPRICED, entries blocked).
4. The ML approval rule is enforced on every paper-trader construction path (shared rule, the trader
   itself, run_paper.py and the Streamlit app's make_trader), not just by the UI checkbox.

Offline: simulated clock, synthetic candles, network blocked, temporary state.
"""
import ast
import importlib
import json
import math
import os
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import core.paper_trader as pt
from core.paper_trader import PaperSettings, PaperTrader, new_ledger, valid_price
from core.risk_manager import RiskLimits
from core.strategy_approval import (APPROVED, EXPERIMENTAL, MLNotApproved, ml_bundle_status,
                                    resolve_ml_bundle)
from core.trade_execution import LIVE_TRADING_LOCKED
from tests.test_app import DATA as APP_DATA, app_env, run_app  # noqa: F401  (fixture)
from tests.test_cli import fake_exchange  # noqa: F401  (fixture)
from tests.test_paper_safety import GapMarket, actions, inject, run, trader
from tests.test_paper_trader import Market, no_network  # noqa: F401  (fixture)

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INF, NINF, NAN = float("inf"), float("-inf"), float("nan")


def all_finite(t):
    m = t.metrics()
    vals = [m["equity"], m["equity_conservative"], m["unrealised_pnl"], t.ledger["peak_equity"], t.ledger["cash"]]
    vals += list(t.ledger["last_prices"].values()) + [h["equity"] for h in t.ledger["equity_history"]]
    return all(math.isfinite(float(v)) for v in vals)


# ======================================================================== 1. non-finite prices
@pytest.mark.parametrize("value", [INF, NINF, NAN, 0.0, -5.0, "abc", None])
def test_valid_price_helper(value):
    assert not valid_price(value)


def test_valid_price_accepts_normal_values():
    assert valid_price(1e-9) and valid_price(65000.5) and valid_price("101.5")


@pytest.mark.parametrize("bad", [INF, NINF])
def test_infinite_ticker_never_used_for_entries(tmp_path, bad):
    m = Market()
    t = trader(tmp_path, m, price_fn=lambda p: bad)
    out = run(t, m, 600, ["SYN"])
    assert not actions(out, action="BUY")
    stale = actions(out, "SYN", "DATA_STALE")
    assert stale and all("no fresh ticker" in d["reason"] and "invalid price" in d["reason"] for d in stale)
    assert all_finite(t)


@pytest.mark.parametrize("bid,ask", [(INF, INF), (100.0, INF), (NINF, 100.0), (NAN, 101.0), (100.0, NAN),
                                     (101.0, 100.0), (100.0, 100.0), (0.0, 1.0), (-1.0, 1.0)])
def test_invalid_quotes_never_used(tmp_path, bid, ask):
    m = Market()
    t = trader(tmp_path, m, price_fn=None)
    t.quote_fn = lambda p: SimpleNamespace(bid=bid, ask=ask)
    out = run(t, m, 600, ["SYN"])
    assert not actions(out, action="BUY"), "no entry on an invalid quote"
    stale = actions(out, "SYN", "DATA_STALE")
    assert stale and all("no fresh quote" in d["reason"] for d in stale)
    assert t.ledger["price_info"]["SYN"]["source"] == "candle"   # never recorded as a quote
    assert all_finite(t)


def test_valid_quote_still_works(tmp_path):
    m = Market()
    t = trader(tmp_path, m, price_fn=None)
    t.quote_fn = lambda p: SimpleNamespace(bid=m.price(p) * 0.999, ask=m.price(p) * 1.001)
    out = run(t, m, 600, ["SYN"])
    assert actions(out, "SYN", "BUY") and t.ledger["price_info"]["SYN"]["source"] == "quote"


@pytest.mark.parametrize("bad", [INF, NINF, NAN])
def test_held_position_with_infinite_ticker_is_unpriced_not_sold(tmp_path, bad):
    def down(*a):
        raise ConnectionError("candles down")

    m = Market()
    t = trader(tmp_path, m, data_fn=down, price_fn=lambda p: bad)
    inject(t, "SYN", m.price("SYN"))
    out = t.step([])
    assert not actions(out, "SYN", "SELL") and actions(out, "SYN", "UNPRICED")
    assert "invalid price" in t.ledger["unpriced"]["SYN"]["reason"]
    assert all_finite(t) and t.ledger["peak_equity"] == pytest.approx(1000.0)


@pytest.mark.parametrize("bad", [INF, NAN])
def test_non_finite_candles_rejected(tmp_path, bad):
    m = Market()
    m.df.loc[m.i, "Close"] = bad          # the latest completed candle is corrupt
    t = trader(tmp_path, m, price_fn=None)
    out = t.step(["SYN"])
    assert [d["action"] for d in out] == ["DATA_ERROR"] and "non-finite" in out[0]["reason"]
    assert "SYN" not in t.ledger["last_prices"]


def test_non_finite_candles_with_open_position_use_live_price(tmp_path):
    m = Market()
    entry = m.price("SYN")
    t = trader(tmp_path, m, price_fn=lambda p: entry * 0.95)
    inject(t, "SYN", entry)
    m.df.loc[m.i, "High"] = INF
    out = t.step([])
    sells = actions(out, "SYN", "SELL")
    assert len(sells) == 1 and sells[0]["reason"] == "stop_loss"
    assert math.isfinite(t.ledger["trades"][-1]["exit_price"])


def test_execution_and_mark_refuse_invalid_prices(tmp_path):
    m = Market()
    t = trader(tmp_path, m)
    pos = inject(t, "SYN", m.price("SYN"))
    cash = t.ledger["cash"]
    for bad in (INF, NINF, NAN, 0.0):
        rec = t._sell(pos, bad, "stop_loss")
        assert rec["action"] == "SELL_FAILED" and "invalid execution price" in rec["reason"]
    assert t.ledger["cash"] == cash and "SYN" in t.ledger["positions"]
    assert t.ledger["pending_exits"]["SYN"] == "stop_loss"   # retried once a valid price exists
    t._step_time = t.now_fn().isoformat()
    with pytest.raises(ValueError):
        t._mark("SYN", INF, "ticker")
    assert t._buy("SYN", pd.Series({"ATR": 1.0, "signal": 1, "confidence": 1, "regime": "r", "strategy": "s"}),
                  NAN)["action"] == "SKIP"


def test_stored_non_finite_prices_discarded_on_load(tmp_path):
    led = new_ledger(1000.0, EXPERIMENTAL)
    led["last_prices"] = {"SYN": NAN, "OTHER": INF, "OK": 5.0}
    (tmp_path / "paper_ledger.json").write_text(json.dumps(led))   # json writes NaN / Infinity literals
    t = PaperTrader(PaperSettings(mode=EXPERIMENTAL, risk=RiskLimits(kill_switch_file="")), str(tmp_path),
                    data_fn=lambda *a: None)
    assert t.ledger["last_prices"] == {"OK": 5.0}


# ======================================================================== 2. candle timestamps
def candle_trader(tmp_path, m, after_close):
    """Trader with no live feed whose clock is ``after_close`` past the close of the latest candle."""
    close = m.df["timestamp"].iloc[m.i] + timedelta(minutes=5)
    return trader(tmp_path, m, price_fn=None, now_fn=lambda: (close + after_close).to_pydatetime()), close


def test_candle_price_carries_candle_close_time(tmp_path):
    m = Market()
    t, close = candle_trader(tmp_path, m, timedelta(minutes=9))   # 9 min old: not yet stale (limit 10 min)
    inject(t, "SYN", float(m.df["Close"].iloc[m.i]), stop_frac=0.5)
    t.step(["SYN"])
    info = t.ledger["price_info"]["SYN"]
    assert info["source"] == "candle"
    assert pd.Timestamp(info["time"]) == close
    assert pd.Timestamp(info["recorded"]) == close + timedelta(minutes=9)
    assert t.price_age_seconds("SYN") == pytest.approx(540.0)
    assert t.metrics()["price_age_s"]["SYN"] == pytest.approx(540.0), "an old candle must not look 0 s old"
    assert "SYN" not in t.ledger["unpriced"]


def test_staleness_threshold_unchanged(tmp_path):
    m = Market()
    t, _ = candle_trader(tmp_path, m, timedelta(minutes=10, seconds=1))
    inject(t, "SYN", float(m.df["Close"].iloc[m.i]), stop_frac=0.5)
    out = t.step(["SYN"])
    assert actions(out, "SYN", "UNPRICED") and "latest candle is stale" in out[-1]["reason"]


def test_live_prices_keep_processing_time(tmp_path):
    m = Market()
    t = trader(tmp_path, m)
    t.step(["SYN"])
    info = t.ledger["price_info"]["SYN"]
    assert info["source"] == "ticker" and info["time"] == info["recorded"] == m.now().isoformat()
    assert t.price_age_seconds("SYN") == 0.0
    t.quote_fn = lambda p: SimpleNamespace(bid=m.price(p) * 0.999, ask=m.price(p) * 1.001)
    m.i += 1
    t.step(["SYN"])
    info = t.ledger["price_info"]["SYN"]
    assert info["source"] == "quote" and info["time"] == m.now().isoformat()


# ======================================================================== 3. fail closed on exceptions
def _boom(*a, **k):
    raise RuntimeError("simulated failure during position management")


@pytest.mark.parametrize("where", ["bar_replay", "latest_price_check"])
def test_exception_after_mark_fails_closed(tmp_path, monkeypatch, where):
    m = Market()
    t = trader(tmp_path, m)
    inject(t, "SYN", m.price("SYN"), stop_frac=0.5)
    if where == "bar_replay":
        monkeypatch.setattr(pt, "check_exit", _boom)
        m.i += 1                                    # a new completed bar exists, so bar replay runs
    else:
        monkeypatch.setattr(t, "_latest_price_exit", _boom)
    out = run(t, m, 600, ["OTHER"])                 # OTHER: same candles, flat, has entry signals
    info = t.ledger["price_info"]["SYN"]
    assert info["recorded"] == t.ledger["equity_history"][-1]["time"], "the price WAS marked before the failure"
    assert actions(out, "SYN", "ERROR")
    unp = actions(out, "SYN", "UNPRICED")
    assert len(unp) == 1 and "position management failed" in unp[0]["reason"]
    assert "SYN" in t.ledger["unpriced"] and t.metrics()["equity_reliable"] is False
    assert not actions(out, "OTHER", "BUY"), "entries must stay blocked while monitoring is unreliable"
    blocked = actions(out, "OTHER", "BLOCKED")
    assert blocked and all("without a fresh price: SYN" in d["reason"] for d in blocked)
    assert all(h["reliable"] is False for h in t.ledger["equity_history"])
    monkeypatch.undo()                              # management works again
    out = t.step(["OTHER"])
    assert actions(out, "SYN", "PRICED") or "SYN" not in t.ledger["positions"]
    assert "SYN" not in t.ledger["unpriced"]


def test_exception_on_flat_pair_does_not_flag_anything(tmp_path, monkeypatch):
    m = Market()
    t = trader(tmp_path, m)
    monkeypatch.setattr(pt, "generate_signals", _boom)
    out = t.step(["SYN"])
    assert [d["action"] for d in out] == ["ERROR"] and t.ledger["unpriced"] == {}


# ======================================================================== 4. ML approval enforcement
def fake_bundle(useful, p=0.8):
    """A bundle with the real feature list and a model that always predicts probability ``p``.

    The report is complete and consistent with ``useful`` (test values only, not real model results):
    - useful=True: figures that pass core.ml_filter.edge_check() (AUC 0.60, 20 accepted trades, +0.20R accepted vs
      +0.05R for every signal);
    - useful=False: figures that fail it (AUC 0.50, 0R accepted, not above every signal)."""
    from core.ml_filter import FEATURES, MODEL_VERSION

    class Model:
        def predict_proba(self, X):
            return np.tile([1 - p, p], (len(X), 1))

    if useful:
        evidence = {"validation_auc": 0.60, "validation_accepted_trades": 20,
                    "validation_expectancy_r_accepted": 0.20, "validation_expectancy_r_all": 0.05}
    else:
        evidence = {"validation_auc": 0.50, "validation_accepted_trades": 20,
                    "validation_expectancy_r_accepted": 0.0, "validation_expectancy_r_all": 0.0}
    report = {"useful": useful, "version": MODEL_VERSION, **evidence, "trained_at": "2026-11-02T00:00:00"}
    return {"model": Model(), "features": list(FEATURES), "report": report}


USEFUL, USELESS = fake_bundle(True), fake_bundle(False)


@pytest.fixture
def verify(monkeypatch):
    """Stands in for the independent ML verifier, which does not exist yet: in production
    ``core.strategy_approval.ml_independent_verification_problem`` refuses every bundle, so nothing is "validated".
    ``verify(b, ...)`` marks exactly those bundle objects as independently verified; ``by_report=True`` also accepts
    copies with an equal report and the same model class (needed after a pickle round trip). Every other bundle is
    still refused. Used only to keep the "validated" path tested; the screening rule is still applied."""
    import core.strategy_approval as sa
    real = sa.ml_independent_verification_problem
    verified = []

    def same(b, v, by_report):
        return b is v or (by_report and isinstance(b, dict) and b.get("report") == v.get("report")
                          and type(b.get("model")) is type(v.get("model")))

    monkeypatch.setattr(sa, "ml_independent_verification_problem",
                        lambda b: None if any(same(b, v, r) for v, r in verified) else real(b))

    def mark(*bundles, by_report=False):
        verified.extend((b, by_report) for b in bundles)
    return mark


def _raise():
    raise OSError("corrupt pickle")


@pytest.mark.parametrize("mode,want,loader,use_ml,status,passed", [
    (APPROVED, False, lambda: USEFUL, False, "off", False),
    (APPROVED, True, lambda: USEFUL, True, "validated", True),          # once independently verified (simulated)
    (APPROVED, True, lambda: dict(USEFUL), False, "off", False),        # v6: same screening pass, NOT verified
    (APPROVED, True, lambda: USELESS, False, "off", False),
    (APPROVED, True, lambda: None, False, "off", False),                 # missing or incompatible version
    (APPROVED, True, _raise, False, "off", False),                       # unreadable
    (APPROVED, True, lambda: {"report": {"useful": True}}, False, "off", False),   # malformed: no model
    (APPROVED, True, lambda: "not a bundle", False, "off", False),
    (EXPERIMENTAL, True, lambda: USELESS, True, "unvalidated", True),
    (EXPERIMENTAL, True, lambda: USEFUL, True, "validated", True),
    (EXPERIMENTAL, True, lambda: dict(USEFUL), True, "unvalidated", True),   # v6: allowed here only, labelled
    (EXPERIMENTAL, True, lambda: None, False, "off", False),
    (EXPERIMENTAL, False, lambda: USELESS, False, "off", False),
])
def test_resolve_ml_bundle_rule(verify, mode, want, loader, use_ml, status, passed):
    verify(USEFUL)     # only the USEFUL object itself; dict(USEFUL) is a copy verify() was not given
    d = resolve_ml_bundle(mode, want, loader)
    assert (d.use_ml, d.status, d.bundle is not None) == (use_ml, status, passed)
    if status == "unvalidated":
        assert "NOT validated" in d.reason


def test_ml_bundle_status(verify):
    assert ml_bundle_status(None) == "missing"
    assert ml_bundle_status({"model": 1}) == "invalid"
    assert ml_bundle_status({"model": 1, "report": {"useful": "yes"}}) == "invalid"   # v3: an int is not a model
    assert ml_bundle_status(dict(USEFUL, report=dict(USEFUL["report"], useful="yes"))) == "unvalidated"  # only True
    # v6: passing the screening thresholds in its own report is not validation ...
    assert ml_bundle_status(USEFUL) == "unvalidated" and ml_bundle_status(USELESS) == "unvalidated"
    verify(USEFUL, USELESS)                                     # ... independent verification (simulated) is needed
    assert ml_bundle_status(USEFUL) == "validated" and ml_bundle_status(USELESS) == "unvalidated"


def _settings(tmp_path, mode, use_ml=True):
    return PaperSettings(mode=mode, use_ml=use_ml, risk=RiskLimits(kill_switch_file=str(tmp_path / "KS")))


def test_trader_refuses_unvalidated_model_in_approved_mode(tmp_path):
    """Last line of defence: even a caller that skips resolve_ml_bundle cannot bypass the rule."""
    with pytest.raises(MLNotApproved):
        PaperTrader(_settings(tmp_path, APPROVED), str(tmp_path), data_fn=lambda *a: None, ml_bundle=USELESS)
    with pytest.raises(MLNotApproved):   # even with use_ml off: never hand it to the validated account
        PaperTrader(_settings(tmp_path, APPROVED, False), str(tmp_path), data_fn=lambda *a: None,
                    ml_bundle=USELESS)
    with pytest.raises(ValueError):
        PaperTrader(_settings(tmp_path, APPROVED), str(tmp_path), data_fn=lambda *a: None, ml_bundle={"x": 1})


def test_trader_use_ml_reflects_model(tmp_path, verify):
    s = _settings(tmp_path, APPROVED)
    t = PaperTrader(s, str(tmp_path / "a"), data_fn=lambda *a: None, ml_bundle=None)
    assert s.use_ml is False and t.ml_status == "off" and t.metrics()["ml_filter"] == "off"
    s = _settings(tmp_path, APPROVED)                    # v6: a self-reported screening pass is refused here
    with pytest.raises(MLNotApproved, match="not independently verified"):
        PaperTrader(s, str(tmp_path / "b"), data_fn=lambda *a: None, ml_bundle=USEFUL)
    verify(USEFUL)                                       # once independently verified (simulated)
    s = _settings(tmp_path, APPROVED)
    t = PaperTrader(s, str(tmp_path / "b"), data_fn=lambda *a: None, ml_bundle=USEFUL)
    assert s.use_ml is True and t.ml_status == "validated"
    s = _settings(tmp_path, EXPERIMENTAL)
    t = PaperTrader(s, str(tmp_path / "c"), data_fn=lambda *a: None, ml_bundle=USELESS)
    assert s.use_ml is True and t.ml_status == "unvalidated"


def test_experimental_unvalidated_model_is_labelled_in_decisions(tmp_path):
    m = Market()
    s = _settings(tmp_path, EXPERIMENTAL)
    s.interval, s.lookback = "5m", 400
    s.risk = RiskLimits(kill_switch_file=str(tmp_path / "KS"), max_drawdown_pct=0.5, max_daily_loss_pct=0.5,
                        max_cost_to_risk=10.0)
    t = PaperTrader(s, str(tmp_path), data_fn=m.klines, price_fn=m.price, now_fn=m.now,
                    ml_bundle=fake_bundle(False, p=0.3))   # below the 0.55 threshold: every entry is filtered
    out = run(t, m, 600, ["SYN"])
    used = actions(out, "SYN", "FILTERED")
    assert used and all(d["ml_proba"] == pytest.approx(0.3) and d["ml_validated"] is False for d in used)
    assert t.metrics()["ml_filter"] == "unvalidated"


# --- command-line runner: the real construction path in run_paper.main
@pytest.fixture
def runner_capture(fake_exchange, monkeypatch):  # noqa: F811
    import run_paper
    importlib.reload(run_paper)
    made = []
    real_trader, real_build = run_paper.PaperTrader, run_paper.build_settings

    class Capturing(real_trader):
        def __init__(self, settings, *a, **k):
            super().__init__(settings, *a, **k)
            made.append({"mode": settings.mode, "use_ml": settings.use_ml, "bundle": k.get("ml_bundle"),
                         "ml_status": self.ml_status})

    def build_with_ml(*a, **k):      # as if config.yaml had ml.enabled: true
        bt, paper = real_build(*a, **k)
        paper.use_ml = True
        return bt, paper

    monkeypatch.setattr(run_paper, "PaperTrader", Capturing)
    monkeypatch.setattr(run_paper, "build_settings", build_with_ml)
    return run_paper, made


@pytest.mark.parametrize("model,experimental,verified,use_ml,status", [
    (USELESS, False, True, False, "off"),
    (None, False, False, False, "off"),
    (USEFUL, False, True, True, "validated"),
    (USEFUL, False, False, False, "off"),                       # v6: screening pass alone is refused
    (USELESS, True, False, True, "unvalidated"),
    (USEFUL, True, False, True, "unvalidated"),
    (None, True, False, False, "off"),
])
def test_run_paper_applies_ml_rule(verify, runner_capture, monkeypatch, model, experimental, verified, use_ml,
                                   status):
    if verified:
        verify(model)
    run_paper, made = runner_capture
    monkeypatch.setattr(run_paper, "load_bundle", lambda path: model)
    args = ["--pairs", "BTCUSDT", "--steps", "1", "--every", "0"] + (["--experimental"] if experimental else [])
    assert run_paper.main(args) == 0
    assert len(made) == 1
    got = made[0]
    assert (got["use_ml"], got["ml_status"], got["bundle"] is not None) == (use_ml, status, use_ml)


# --- Streamlit app: the real construction path in main.make_trader
@pytest.fixture
def app_capture(app_env, monkeypatch):  # noqa: F811
    import core.ml_filter
    made = []
    real_trader = pt.PaperTrader

    class Capturing(real_trader):
        def __init__(self, settings, *a, **k):
            super().__init__(settings, *a, **k)
            made.append({"mode": settings.mode, "use_ml": settings.use_ml, "bundle": k.get("ml_bundle"),
                         "ml_status": self.ml_status})

    monkeypatch.setattr(pt, "PaperTrader", Capturing)     # main.py imports it at run time
    return core.ml_filter, made


@pytest.mark.parametrize("model,experimental,verified,use_ml,status", [
    (USELESS, False, True, False, "off"),
    (None, False, False, False, "off"),
    (USEFUL, False, True, True, "validated"),
    (USEFUL, False, False, False, "off"),                       # v6: screening pass alone is refused
    (USELESS, True, False, True, "unvalidated"),
])
def test_app_make_trader_applies_ml_rule(verify, app_capture, monkeypatch, model, experimental, verified, use_ml,
                                         status):
    if verified:
        verify(model)
    ml_filter, made = app_capture
    monkeypatch.setattr(ml_filter, "load_bundle", lambda path=None: model)
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(APP_ROOT, "main.py"), default_timeout=300)
    at.session_state["use_ml"] = True       # ML requested in the session, whatever the checkbox shows
    if experimental:
        at.session_state["paper_mode"] = EXPERIMENTAL
        at.session_state["paper_exp_ack"] = True
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    mode = EXPERIMENTAL if experimental else APPROVED
    paper = [d for d in made if d["mode"] == mode]
    assert paper, made
    for d in paper:
        assert (d["use_ml"], d["ml_status"], d["bundle"] is not None) == (use_ml, status, use_ml)
    if model is USELESS:   # the validated account never receives it, on any tab
        assert all(d["bundle"] is None for d in made if d["mode"] == APPROVED)
    if status == "unvalidated":
        assert any("NOT validated" in w.value for w in at.warning)


# --- no path may construct a paper trader with a model that skipped the shared rule
def _function_source(path, name):
    tree = ast.parse(open(path, encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(open(path, encoding="utf-8").read(), node)
    raise AssertionError(f"{name} not found in {path}")


@pytest.mark.parametrize("path,func", [("main.py", "make_trader"), ("run_paper.py", "main")])
def test_construction_paths_use_shared_ml_rule(path, func):
    src = _function_source(os.path.join(APP_ROOT, path), func)
    assert "resolve_ml_bundle(" in src, f"{path}:{func} must get its ML model through resolve_ml_bundle"
    passes_resolved = "ml_bundle=ml.bundle" in src or (
        "settings.use_ml, bundle = ml.use_ml, ml.bundle" in src and "ml_bundle=bundle" in src)
    assert passes_resolved, f"{path}:{func} must pass only the bundle returned by resolve_ml_bundle"
    assert "settings.use_ml = ml.use_ml" in src or "settings.use_ml, bundle = ml.use_ml, ml.bundle" in src
    assert src.count("load_bundle(") == 1, f"{path}:{func} must load the model only inside resolve_ml_bundle"


def test_live_trading_still_locked():
    assert LIVE_TRADING_LOCKED is True
