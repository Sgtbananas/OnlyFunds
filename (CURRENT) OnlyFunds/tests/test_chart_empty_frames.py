"""price_chart and signal_chart with no signal rows give a labelled empty figure instead of crashing."""
import logging

import pandas as pd
import plotly.graph_objects as go
import pytest

from core import dashboard

SIG = pd.DataFrame({"Open": [1.0, 2.0], "High": [2.0, 3.0], "Low": [0.5, 1.5], "Close": [1.5, 2.5], "rsi": [40.0, 60.0],
                    "macd": [0.1, 0.2], "macd_signal": [0.1, 0.1], "macd_hist": [0.0, 0.1], "signal": [0.1, 0.6],
                    "confidence": [0.2, 0.7]})
EMPTY = pytest.mark.parametrize("sig", [None, pd.DataFrame(), SIG.iloc[:0]], ids=["none", "no_columns", "no_rows"])


def notes(fig):
    return [a.text for a in fig.layout.annotations]


@EMPTY
def test_price_chart_without_rows(sig, caplog):
    with caplog.at_level(logging.WARNING):
        fig = dashboard.price_chart(sig, "BTC/USDT")
    assert isinstance(fig, go.Figure) and len(fig.data) == 0 and "No data" in notes(fig)
    assert "price_chart" in caplog.text and "BTC/USDT" in caplog.text


@EMPTY
def test_price_chart_without_rows_still_shows_trades(sig):
    trades = pd.DataFrame({"entry_time": ["2026-01-01"], "entry_price": [1.0], "exit_time": ["2026-01-02"],
                           "exit_price": [2.0], "exit_reason": ["tp"]})
    assert [t.name for t in dashboard.price_chart(sig, "BTC/USDT", trades).data] == ["buy", "sell"]


@EMPTY
def test_signal_chart_without_rows_keeps_the_threshold_line(sig, caplog):
    with caplog.at_level(logging.WARNING):
        fig = dashboard.signal_chart(sig, 0.5)
    assert len(fig.data) == 0 and [s.y0 for s in fig.layout.shapes] == [0.5] and "No data" in notes(fig)
    assert "signal_chart" in caplog.text


def test_charts_with_rows_are_unchanged(caplog):
    price, signal = dashboard.price_chart(SIG, "BTC/USDT"), dashboard.signal_chart(SIG, 0.5)
    assert [t.name for t in price.data] == ["Price", "RSI", "MACD hist", "MACD", "Signal"] and len(price.layout.shapes) == 2
    assert [t.name for t in signal.data] == ["signal", "confidence"]
    assert "No data" not in notes(price) + notes(signal) and not caplog.records


def test_rows_without_the_needed_columns_still_fail_loudly():
    with pytest.raises(KeyError):
        dashboard.signal_chart(pd.DataFrame({"x": [1]}), 0.5)
