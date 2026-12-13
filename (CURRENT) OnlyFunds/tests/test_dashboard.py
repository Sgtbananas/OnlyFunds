"""Tests for the paper equity frame and equity chart builders in core.dashboard."""
import math

import pandas as pd
import pytest

from core import dashboard


def _row(t, eq, **extra):
    return {"time": t, "equity": eq, **extra}


def test_paper_equity_frame_sorts_and_computes_peak_and_drawdown():
    hist = [_row("2026-12-01T02:00:00+00:00", 90.0, reliable=True),
            _row("2026-12-01T00:00:00+00:00", 100.0),
            _row("2026-12-01T01:00:00+00:00", 110.0),
            _row("2026-12-01T03:00:00+00:00", 121)]
    df = dashboard.paper_equity_frame(hist)
    assert list(df.columns) == ["time", "equity", "peak", "drawdown_pct"]
    assert list(df["equity"]) == [100.0, 110.0, 90.0, 121.0]
    assert df["time"].is_monotonic_increasing
    assert list(df["peak"]) == [100.0, 110.0, 110.0, 121.0]
    assert df["drawdown_pct"].iloc[0] == 0.0
    assert df["drawdown_pct"].iloc[2] == pytest.approx((90 / 110 - 1) * 100)
    assert df["drawdown_pct"].iloc[3] == 0.0
    assert df["equity"].dtype == float


def test_paper_equity_frame_accepts_naive_timestamps_as_utc():
    df = dashboard.paper_equity_frame([_row("2026-12-01T00:00:00", 100.0)])
    assert str(df["time"].dt.tz) == "UTC"


def test_paper_equity_frame_zero_equity_has_no_division_error():
    df = dashboard.paper_equity_frame([_row("2026-12-01T00:00:00Z", 0.0), _row("2026-12-01T01:00:00Z", 0)])
    assert list(df["drawdown_pct"]) == [0.0, 0.0]


def test_paper_equity_frame_empty_list_gives_empty_frame_with_columns():
    df = dashboard.paper_equity_frame([])
    assert df.empty
    assert list(df.columns) == ["time", "equity", "peak", "drawdown_pct"]


@pytest.mark.parametrize("bad", [None, {}, "[]", ({"time": "x", "equity": 1},)])
def test_paper_equity_frame_rejects_non_list(bad):
    with pytest.raises(ValueError, match=r"paper_equity_frame: equity_history must be a list"):
        dashboard.paper_equity_frame(bad)


def test_paper_equity_frame_missing_keys_names_rows():
    hist = [_row("2026-12-01T00:00:00Z", 100.0), {"time": "2026-12-01T01:00:00Z"}, {"equity": 5.0}, "junk"]
    with pytest.raises(ValueError) as err:
        dashboard.paper_equity_frame(hist)
    msg = str(err.value)
    assert "paper_equity_frame" in msg and "3 malformed" in msg and "of 4" in msg
    assert "not a dict with 'time' and 'equity': rows [1, 2, 3]" in msg


@pytest.mark.parametrize("bad_time", ["not a date", "", None, 12345])
def test_paper_equity_frame_bad_time(bad_time):
    with pytest.raises(ValueError, match=r"time is not a parseable ISO timestamp: rows \[1\]"):
        dashboard.paper_equity_frame([_row("2026-12-01T00:00:00Z", 100.0), _row(bad_time, 100.0)])


@pytest.mark.parametrize("bad_eq", ["100", None, True, [1.0]])
def test_paper_equity_frame_non_numeric_equity(bad_eq):
    with pytest.raises(ValueError, match=r"equity is not a number: rows \[0\]"):
        dashboard.paper_equity_frame([_row("2026-12-01T00:00:00Z", bad_eq)])


@pytest.mark.parametrize("bad_eq", [math.nan, math.inf, -math.inf, -1.0])
def test_paper_equity_frame_non_finite_or_negative_equity(bad_eq):
    with pytest.raises(ValueError, match=r"equity is not a finite non-negative number: rows \[0\]"):
        dashboard.paper_equity_frame([_row("2026-12-01T00:00:00Z", bad_eq), _row("2026-12-01T01:00:00Z", 1.0)])


def test_paper_equity_frame_reports_every_condition_together():
    hist = [_row("bad", 1.0), _row("2026-12-01T00:00:00Z", math.nan), 7]
    with pytest.raises(ValueError) as err:
        dashboard.paper_equity_frame(hist)
    msg = str(err.value)
    assert "rows [0]" in msg and "rows [1]" in msg and "rows [2]" in msg


def test_equity_chart_with_drawdown_has_three_traces():
    df = dashboard.paper_equity_frame([_row("2026-12-01T00:00:00Z", 100.0), _row("2026-12-01T01:00:00Z", 95.0)])
    fig = dashboard.equity_chart(df, "Paper equity")
    names = [t.name for t in fig.data]
    assert names == ["equity", "peak", "drawdown %"]
    assert list(fig.data[2].y) == pytest.approx([0.0, -5.0])
    assert fig.layout.title.text == "Paper equity"


def test_equity_chart_without_drawdown_column_unchanged():
    df = pd.DataFrame({"time": ["2026-12-01", "2026-12-02"], "equity": [100.0, 101.0]})
    fig = dashboard.equity_chart(df)
    assert [t.name for t in fig.data] == ["equity", "peak"]


def test_equity_chart_empty_frame_has_no_traces():
    assert len(dashboard.equity_chart(dashboard.paper_equity_frame([])).data) == 0
