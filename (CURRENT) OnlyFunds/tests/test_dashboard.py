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


@pytest.mark.parametrize("bad", [None, [], {"time": ["2026-01-01"], "equity": [1.0]}])
def test_equity_chart_rejects_non_dataframe(bad):
    with pytest.raises(ValueError, match=rf"equity_chart: equity must be a DataFrame, got {type(bad).__name__}"):
        dashboard.equity_chart(bad)


@pytest.mark.parametrize("bad_time", ["not-a-timestamp", "", None, pd.NaT])
def test_equity_chart_bad_time_raises_instead_of_dropping_the_point(bad_time):
    df = pd.DataFrame({"time": ["2026-01-01", bad_time], "equity": [100.0, 105.0]})
    with pytest.raises(ValueError, match=r"equity_chart: 1 of 2 value\(s\) in column 'time' .*rows \[1\]"):
        dashboard.equity_chart(df)


def test_equity_chart_bad_time_names_custom_column_and_position_not_index():
    df = pd.DataFrame({"when": ["x", "2026-01-01", "y"], "equity": [1.0, 2.0, 3.0]}, index=[7, 8, 9])
    with pytest.raises(ValueError, match=r"2 of 3 value\(s\) in column 'when' .*rows \[0, 2\], first bad value 'x'"):
        dashboard.equity_chart(df, x_col="when")


def test_equity_chart_long_bad_row_list_is_shortened():
    df = pd.DataFrame({"time": ["x"] * 25, "equity": [1.0] * 25})
    with pytest.raises(ValueError, match=r"25 of 25 .*18, 19\] \.\.\."):
        dashboard.equity_chart(df)


def test_equity_chart_plots_every_valid_time_in_mixed_formats():
    df = pd.DataFrame({"time": ["2026-01-01", "2026-01-02 03:04:05", "2026-01-03T00:00:00.5+00:00",
                                "2026-01-04T01:00:00+01:00"], "equity": [1.0, 2.0, 3.0, 4.0]})
    fig = dashboard.equity_chart(df)
    want = [pd.Timestamp(t, tz="UTC") for t in ("2026-01-01", "2026-01-02 03:04:05", "2026-01-03 00:00:00.5",
                                               "2026-01-04")]
    for trace in fig.data:
        assert list(pd.to_datetime(list(trace.x), utc=True)) == want


def test_equity_chart_without_time_column_uses_the_index():
    fig = dashboard.equity_chart(pd.DataFrame({"equity": [1.0, 2.0]}, index=[5, 6]))
    assert list(fig.data[0].x) == [5, 6]


_TWO_TIMES = ["2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"]


@pytest.mark.parametrize("raw", [["100", "20"], [100, "20"], ["100.0", 20]])
def test_equity_chart_numeric_strings_give_numeric_peak(raw):
    # A raw '20' > '100' gave a lexicographic peak; mixed int/str made cummax raise TypeError.
    fig = dashboard.equity_chart(pd.DataFrame({"time": _TWO_TIMES, "equity": raw}))
    traces = {t.name: t for t in fig.data}
    assert list(traces["equity"].y) == [100.0, 20.0]
    assert all(isinstance(v, float) for v in traces["equity"].y)
    assert list(traces["peak"].y) == [100.0, 100.0]


def test_equity_chart_string_drawdown_is_plotted_as_floats():
    df = pd.DataFrame({"time": _TWO_TIMES, "equity": ["100", "80"], "drawdown_pct": ["0", "-20.5"]})
    fig = dashboard.equity_chart(df)
    dd = [t for t in fig.data if t.name == "drawdown %"][0]
    assert list(dd.y) == [0.0, -20.5]
    assert all(isinstance(v, float) for v in dd.y)


def test_equity_chart_peak_ignores_non_default_index():
    df = pd.DataFrame({"equity": ["5", "100", "20"]}, index=[30, 10, 20])
    fig = dashboard.equity_chart(df)
    assert list(fig.data[1].y) == [5.0, 100.0, 100.0]


@pytest.mark.parametrize("col, frame", [
    ("equity", {"time": _TWO_TIMES, "equity": ["100", "abc"]}),
    ("equity", {"time": _TWO_TIMES, "equity": ["100", None]}),
    ("equity", {"time": _TWO_TIMES, "equity": ["100", True]}),
    ("drawdown_pct", {"time": _TWO_TIMES, "equity": [100, 90], "drawdown_pct": ["0", "inf"]}),
])
def test_equity_chart_non_numeric_values_still_raise(col, frame):
    with pytest.raises(ValueError, match=rf"equity_chart: 1 of 2 value\(s\) in column '{col}' .*rows \[1\]"):
        dashboard.equity_chart(pd.DataFrame(frame))


def test_equity_chart_missing_drawdown_values_column_is_not_required():
    fig = dashboard.equity_chart(pd.DataFrame({"time": _TWO_TIMES, "equity": ["1", "2"]}))
    assert [t.name for t in fig.data] == ["equity", "peak"]
