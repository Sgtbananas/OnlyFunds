"""r_stats must surface, not silently drop, trades with invalid r_multiple (task 334)."""
import math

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
