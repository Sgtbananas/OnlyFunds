"""r_stats must surface, not silently drop, trades with invalid r_multiple (task 334)."""
import math
import re

import numpy as np
import pandas as pd
import pytest

from core.monitoring import grouped, r_stats

FINITE = [1.0, -1.0, 2.0, -0.5, 0.0]
EXPECTED_KEYS = {"trades", "expectancy_r", "win_rate_pct", "avg_win_r", "avg_loss_r",
                 "profit_factor_r", "total_r", "max_drawdown_r"}


def test_all_finite_input_keeps_previous_keys_and_values():
    out = r_stats(pd.Series(FINITE))
    assert set(out) == EXPECTED_KEYS
    assert out["trades"] == 5
    assert out["expectancy_r"] == pytest.approx(0.3)
    assert out["win_rate_pct"] == pytest.approx(40.0)
    assert out["avg_win_r"] == pytest.approx(1.5)
    assert out["avg_loss_r"] == pytest.approx(-0.5)
    assert out["profit_factor_r"] == pytest.approx(2.0)
    assert out["total_r"] == pytest.approx(1.5)
    assert out["max_drawdown_r"] == pytest.approx(1.0)


def test_nan_and_inf_are_excluded_and_counted():
    base = r_stats(pd.Series(FINITE))
    out = r_stats(pd.Series(FINITE + [np.nan, math.inf, -math.inf]))
    assert out["excluded_invalid_r"] == 3
    assert "excluded" in out["note"] and "risk_amount" in out["note"]
    for key in EXPECTED_KEYS:
        assert out[key] == pytest.approx(base[key])


def test_none_in_object_series_counts_as_excluded():
    out = r_stats(pd.Series([1.0, None, -1.0], dtype=object))
    assert out["trades"] == 2
    assert out["excluded_invalid_r"] == 1


def test_all_invalid_input_reports_zero_trades_with_exclusion_visible():
    out = r_stats(pd.Series([np.nan, np.nan, math.inf]))
    assert out["trades"] == 0
    assert out["excluded_invalid_r"] == 3
    assert "note" in out


def test_empty_input_returns_only_zero_trades():
    assert r_stats(pd.Series([], dtype=float)) == {"trades": 0}


def test_non_numeric_value_raises_value_error_naming_function_and_value():
    with pytest.raises(ValueError, match=r"r_stats.*'abc'"):
        r_stats(pd.Series([1.0, "abc", -1.0], dtype=object))


def test_grouped_propagates_exclusions_per_group():
    df = pd.DataFrame({"strategy": ["a", "a", "b"], "r_multiple": [1.0, np.nan, -1.0]})
    out = grouped(df, "strategy")
    assert out["a"]["trades"] == 1 and out["a"]["excluded_invalid_r"] == 1
    assert "excluded_invalid_r" not in out["b"]


# ---- task 367: date/time input is rejected, text nan/inf are treated alike, consumers still render

@pytest.mark.parametrize("series", [
    pd.Series(pd.to_datetime(["2026-01-01", "2026-01-02"])),
    pd.Series(pd.to_timedelta([1, 2], unit="h")),
    pd.Series(pd.period_range("2026-01", periods=2, freq="M")),
    pd.Series(pd.Categorical(["a", "b"])),
], ids=["datetime64", "timedelta64", "period", "category"])
def test_non_numeric_dtype_raises_naming_function_and_dtype(series):
    with pytest.raises(ValueError, match=r"r_stats.*dtype " + re.escape(str(series.dtype))):
        r_stats(series)


def test_all_nat_datetime_series_raises_instead_of_counting_excluded():
    with pytest.raises(ValueError, match=r"r_stats.*datetime64"):
        r_stats(pd.Series([pd.NaT, pd.NaT], dtype="datetime64[ns]"))


@pytest.mark.parametrize("value", [pd.Timestamp("2026-01-01"), pd.Timedelta(hours=1), pd.NaT,
                                   np.datetime64("2026-01-01"), np.timedelta64(5, "s")],
                         ids=["Timestamp", "Timedelta", "NaT", "np.datetime64", "np.timedelta64"])
def test_date_time_value_in_object_series_raises(value):
    with pytest.raises(ValueError, match=r"r_stats.*dtype object.*date/time value"):
        r_stats(pd.Series([1.0, value, -1.0], dtype=object))


@pytest.mark.parametrize("text", ["nan", "NaN", " nan ", "inf", "-inf", "Infinity", " -INF "])
def test_text_nan_and_inf_are_excluded_and_counted_alike(text):
    out = r_stats(pd.Series(FINITE + [text], dtype=object))
    assert out["excluded_invalid_r"] == 1
    assert out["trades"] == len(FINITE)
    assert out["expectancy_r"] == pytest.approx(r_stats(pd.Series(FINITE))["expectancy_r"])


def test_numeric_text_still_parses_and_other_text_still_raises():
    assert r_stats(pd.Series(["1.0", "-1.0"], dtype=object))["trades"] == 2
    for bad in ["", "n/a", "nanx"]:
        with pytest.raises(ValueError, match=r"r_stats: non-numeric"):
            r_stats(pd.Series([1.0, bad], dtype=object))


def test_string_dtype_series_with_text_nan_is_handled():
    out = r_stats(pd.Series(["1.0", "nan", "-0.5"], dtype="string"))
    assert out["trades"] == 2 and out["excluded_invalid_r"] == 1


def test_reports_render_when_note_and_exclusions_are_present(tmp_path):
    import json

    from core import monitoring
    from core.forward_reports import render

    df = pd.DataFrame({"strategy": ["a", "a", "b"], "pair": ["X", "Y", "X"], "r_multiple": [1.0, np.nan, "inf"]})
    g = grouped(df, "strategy")
    assert "note" in g["a"] and g["b"]["excluded_invalid_r"] == 1
    text = json.dumps(g, default=str)
    assert "excluded_invalid_r" in text

    rendered = render("Weekly", {"Shadow": {"all_time": {**r_stats(df["r_multiple"]), "by_strategy": g}}})
    assert "excluded_invalid_r" in rendered and "risk_amount" in rendered

    paper = tmp_path / "paper"
    paper.mkdir()
    ledger = {"cash": 100.0, "initial_capital": 100.0, "positions": {}, "failed_orders": [], "decisions": [],
              "trades": [{"pair": "X", "regime": "trend", "strategy": "a", "r_multiple": r, "fees": 0.1,
                          "pnl": 1.0, "entry_time": "2026-01-01T00:00:00Z", "exit_time": "2026-01-02T00:00:00Z"}
                         for r in (1.0, None, -0.5)]}
    (paper / "paper_ledger.json").write_text(json.dumps(ledger), encoding="utf-8")
    report = monitoring.report(str(tmp_path), str(tmp_path / "no_runs"))
    assert "excluded_invalid_r" in report and "Forward paper trading" in report
