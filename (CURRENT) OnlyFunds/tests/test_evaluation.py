from core.backtester import BacktestConfig
from core.evaluation import evaluate, verdict
from tests.synthetic import synthetic_regime

GRID = {"threshold": [0.3, 0.45]}


def test_evaluation_structure_and_random_walk_not_credible():
    frames = {"rw": synthetic_regime("random_walk", 2500, seed=3), "range": synthetic_regime("range", 2500, seed=3)}
    ev = evaluate(frames, BacktestConfig(), strategies=("auto", "mean_reversion"), walk_forward_folds=2, grid=GRID)
    assert len(ev["fixed"]) == 4 and len(ev["walk_forward"]) == 4
    v = ev["verdict"]
    assert set(v.columns) == {"dataset", "strategy", "credible_edge", "reasons"}
    assert not v.loc[v["dataset"] == "rw", "credible_edge"].any(), "no edge can exist on a random walk"


def test_verdict_rules():
    import pandas as pd
    fixed = pd.DataFrame([{"dataset": "d", "strategy": "s", "trades": 100, "profit_factor": 1.5,
                           "total_return_pct": 10.0, "buy_and_hold_return_pct": 2.0}])
    wf = pd.DataFrame([{"dataset": "d", "strategy": "s", "oos_compounded_return_pct": 5.0,
                        "oos_buy_hold_compounded_pct": 1.0, "profitable_folds": 3, "folds": 4}])
    assert verdict(fixed, wf)["credible_edge"].iloc[0]
    wf.loc[0, "profitable_folds"] = 2
    assert not verdict(fixed, wf)["credible_edge"].iloc[0]
    fixed.loc[0, "profit_factor"] = 1.05
    assert "profit factor" in verdict(fixed, wf)["reasons"].iloc[0]


def _passing_frames():
    import pandas as pd
    fixed = pd.DataFrame([{"dataset": "d", "strategy": "s", "trades": 50, "profit_factor": 1.5,
                           "total_return_pct": 15.0, "buy_and_hold_return_pct": 5.0}])
    wf = pd.DataFrame([{"dataset": "d", "strategy": "s", "oos_compounded_return_pct": 5.0,
                        "oos_buy_hold_compounded_pct": 1.0, "profitable_folds": 3, "folds": 4}])
    return fixed, wf


def test_verdict_fully_passing_row():
    fixed, wf = _passing_frames()
    v = verdict(fixed, wf)
    assert bool(v["credible_edge"].iloc[0]) is True
    assert v["reasons"].iloc[0] == "passes all checks"


def test_verdict_nan_profit_factor_fails_and_logs(caplog):
    import logging
    fixed, wf = _passing_frames()
    fixed.loc[0, "profit_factor"] = float("nan")
    with caplog.at_level(logging.WARNING, logger="core.evaluation"):
        v = verdict(fixed, wf)
    assert bool(v["credible_edge"].iloc[0]) is False
    assert "missing or NaN profit_factor" in v["reasons"].iloc[0]
    assert any("profit_factor" in m and "'d'" in m and "'s'" in m for m in caplog.messages)


def test_verdict_none_profit_factor_fails():
    fixed, wf = _passing_frames()
    fixed["profit_factor"] = fixed["profit_factor"].astype(object)
    fixed.at[0, "profit_factor"] = None
    v = verdict(fixed, wf)
    assert bool(v["credible_edge"].iloc[0]) is False
    assert "profit_factor" in v["reasons"].iloc[0]


def test_verdict_missing_fixed_column_fails():
    fixed, wf = _passing_frames()
    fixed = fixed.drop(columns=["trades"])
    v = verdict(fixed, wf)
    assert bool(v["credible_edge"].iloc[0]) is False
    assert "missing or NaN trades" in v["reasons"].iloc[0]


def test_verdict_nan_walk_forward_metric_fails(caplog):
    import logging
    fixed, wf = _passing_frames()
    wf.loc[0, "oos_buy_hold_compounded_pct"] = float("nan")
    with caplog.at_level(logging.WARNING, logger="core.evaluation"):
        v = verdict(fixed, wf)
    assert bool(v["credible_edge"].iloc[0]) is False
    assert "missing or NaN walk-forward oos_buy_hold_compounded_pct" in v["reasons"].iloc[0]
    assert any("oos_buy_hold_compounded_pct" in m for m in caplog.messages)


def test_verdict_nan_folds_skips_formatting_without_error():
    fixed, wf = _passing_frames()
    wf.loc[0, "folds"] = float("nan")
    v = verdict(fixed, wf)
    assert bool(v["credible_edge"].iloc[0]) is False
    assert "missing or NaN walk-forward folds" in v["reasons"].iloc[0]


def test_verdict_nan_trades_with_other_failure_keeps_both_reasons():
    fixed, wf = _passing_frames()
    fixed.loc[0, "trades"] = float("nan")
    fixed.loc[0, "profit_factor"] = 1.0
    reasons = verdict(fixed, wf)["reasons"].iloc[0]
    assert "missing or NaN trades" in reasons and "profit factor 1.00" in reasons


def test_verdict_empty_walk_forward_is_not_credible(caplog):
    import logging
    import pandas as pd
    fixed, _ = _passing_frames()
    with caplog.at_level(logging.WARNING, logger="core.evaluation"):
        v = verdict(fixed, pd.DataFrame())
    assert bool(v["credible_edge"].iloc[0]) is False
    assert "no walk-forward OOS results" in v["reasons"].iloc[0]
    assert "no walk-forward OOS results" in caplog.text and "'d'" in caplog.text


def test_verdict_walk_forward_for_other_pair_only_is_not_credible():
    fixed, wf = _passing_frames()
    wf.loc[0, "strategy"] = "other"
    v = verdict(fixed, wf)
    assert bool(v["credible_edge"].iloc[0]) is False
    assert "no walk-forward OOS results" in v["reasons"].iloc[0]


def test_verdict_zero_folds_is_not_credible(caplog):
    import logging
    fixed, wf = _passing_frames()
    wf.loc[0, "folds"] = 0
    wf.loc[0, "profitable_folds"] = 0
    with caplog.at_level(logging.WARNING, logger="core.evaluation"):
        v = verdict(fixed, wf)
    assert bool(v["credible_edge"].iloc[0]) is False
    assert "walk-forward has no folds" in v["reasons"].iloc[0]
    assert "profitable folds" not in v["reasons"].iloc[0]
    assert "folds=0" in caplog.text


def test_evaluate_without_walk_forward_is_not_credible(monkeypatch):
    import core.evaluation as ev_mod

    class _Result:
        metrics = {"trades": 80, "trades_per_day": 1.0, "total_return_pct": 20.0, "buy_and_hold_return_pct": 2.0,
                   "max_drawdown_pct": 5.0, "profit_factor": 2.0, "expectancy": 1.0, "win_rate_pct": 60.0,
                   "sharpe": 2.0, "sortino": 3.0, "fees_paid": 1.0}

    monkeypatch.setattr(ev_mod, "run_backtest", lambda df, cfg, name: _Result())
    out = ev_mod.evaluate({"d": None}, BacktestConfig(), strategies=("auto",), walk_forward_folds=0)
    assert out["walk_forward"].empty
    v = out["verdict"]
    assert bool(v["credible_edge"].iloc[0]) is False
    assert "no walk-forward OOS results" in v["reasons"].iloc[0]


def _evaluate_with_folds(monkeypatch, folds):
    """Run evaluate() with run_backtest/walk_forward mocked so every check but the OOS benchmark passes."""
    import core.evaluation as ev_mod

    class _Result:
        metrics = {"trades": 80, "trades_per_day": 1.0, "total_return_pct": 20.0, "buy_and_hold_return_pct": 2.0,
                   "max_drawdown_pct": 5.0, "profit_factor": 2.0, "expectancy": 1.0, "win_rate_pct": 60.0,
                   "sharpe": 2.0, "sortino": 3.0, "fees_paid": 1.0}

    monkeypatch.setattr(ev_mod, "run_backtest", lambda df, cfg, name: _Result())
    monkeypatch.setattr(ev_mod, "walk_forward", lambda df, cfg, grid, n_folds, pair: {
        "folds": folds, "oos_compounded_return_pct": 1.0, "profitable_folds": 2, "n_folds": 2})
    return ev_mod.evaluate({"d": None}, BacktestConfig(), strategies=("auto",), walk_forward_folds=2)


def _assert_benchmark_missing(out, caplog, condition_fragment):
    import math
    assert math.isnan(out["walk_forward"]["oos_buy_hold_compounded_pct"].iloc[0])
    v = out["verdict"]
    assert bool(v["credible_edge"].iloc[0]) is False
    assert "missing or NaN walk-forward oos_buy_hold_compounded_pct" in v["reasons"].iloc[0]
    msgs = [m for m in caplog.messages if m.startswith("evaluate: OOS buy-and-hold benchmark unavailable")]
    assert msgs and "'d'" in msgs[0] and "'auto'" in msgs[0] and condition_fragment in msgs[0]


def test_evaluate_missing_oos_buy_hold_column_is_nan_not_zero(monkeypatch, caplog):
    import logging
    import pandas as pd
    folds = pd.DataFrame({"oos_trades": [20, 20]})
    with caplog.at_level(logging.WARNING, logger="core.evaluation"):
        out = _evaluate_with_folds(monkeypatch, folds)
    _assert_benchmark_missing(out, caplog, "absent")


def test_evaluate_nan_oos_buy_hold_fold_is_nan_not_underestimated(monkeypatch, caplog):
    import logging
    import pandas as pd
    folds = pd.DataFrame({"oos_trades": [20, 20], "oos_buy_hold_pct": [5.0, float("nan")]})
    with caplog.at_level(logging.WARNING, logger="core.evaluation"):
        out = _evaluate_with_folds(monkeypatch, folds)
    _assert_benchmark_missing(out, caplog, "1 of 2 folds")


def test_evaluate_non_numeric_oos_buy_hold_is_nan(monkeypatch, caplog):
    import logging
    import pandas as pd
    folds = pd.DataFrame({"oos_trades": [20, 20], "oos_buy_hold_pct": [5.0, "bad"]})
    with caplog.at_level(logging.WARNING, logger="core.evaluation"):
        out = _evaluate_with_folds(monkeypatch, folds)
    _assert_benchmark_missing(out, caplog, "non-numeric")


def test_evaluate_empty_folds_is_nan(monkeypatch, caplog):
    import logging
    import pandas as pd
    folds = pd.DataFrame({"oos_trades": pd.Series([], dtype=int), "oos_buy_hold_pct": pd.Series([], dtype=float)})
    with caplog.at_level(logging.WARNING, logger="core.evaluation"):
        out = _evaluate_with_folds(monkeypatch, folds)
    _assert_benchmark_missing(out, caplog, "empty")


def test_evaluate_valid_oos_buy_hold_compounds(monkeypatch, caplog):
    import logging
    import pandas as pd
    folds = pd.DataFrame({"oos_trades": [20, 20], "oos_buy_hold_pct": [10.0, 10.0]})
    with caplog.at_level(logging.WARNING, logger="core.evaluation"):
        out = _evaluate_with_folds(monkeypatch, folds)
    assert abs(out["walk_forward"]["oos_buy_hold_compounded_pct"].iloc[0] - 21.0) < 1e-9
    # OOS 1.0% does not beat a 21% benchmark: the verdict must say so, not report a missing benchmark.
    reasons = out["verdict"]["reasons"].iloc[0]
    assert "walk-forward OOS does not beat buy-and-hold" in reasons
    assert "missing or NaN walk-forward" not in reasons
    assert not any("benchmark unavailable" in m for m in caplog.messages)
