"""core.data_manager: a fetch that gives nothing is reported with its inputs, never passed on or skipped silently."""
import logging

import pandas as pd
import pytest

from core import data_manager as dm


@pytest.fixture(autouse=True)
def venue_open(monkeypatch):
    monkeypatch.setattr(dm.venues, "require_active", lambda *a, **k: None)


def fetches(monkeypatch, result):
    def fetch(pair, interval, lookback):
        if isinstance(result, Exception):
            raise result
        return result
    monkeypatch.setattr(dm, "fetch_klines", fetch)


@pytest.mark.parametrize("result, condition", [(None, "returned None"), (pd.DataFrame(), "returned no candles"),
                                               (RuntimeError("boom"), "RuntimeError: boom")])
def test_update_reports_every_pair_it_could_not_refresh(monkeypatch, caplog, result, condition):
    fetches(monkeypatch, result)
    with caplog.at_level(logging.ERROR):
        assert dm.update_historical_data(["BTCUSDT"], interval="15m", lookback=250) == []
    for part in ("update_historical_data", "BTCUSDT", "15m", "250", condition):
        assert part in caplog.text


def test_update_returns_the_pairs_that_worked(monkeypatch, caplog):
    fetches(monkeypatch, pd.DataFrame({"Close": [1.0]}))
    assert dm.update_historical_data("BTCUSDT") == ["BTCUSDT"] and not caplog.records


@pytest.mark.parametrize("result", [None, pd.DataFrame()], ids=["none", "empty"])
def test_backtest_data_without_candles_is_refused_before_indicators(monkeypatch, caplog, result):
    fetches(monkeypatch, result)
    monkeypatch.setattr(dm, "add_indicators", lambda df: pytest.fail("add_indicators was called"))
    with pytest.raises(ValueError, match="load_data_for_backtest.*BTCUSDT.*5m.*100"):
        dm.load_data_for_backtest("BTCUSDT", "5m", 100)
    assert "load_data_for_backtest" in caplog.text


def test_backtest_data_with_candles_gets_indicators(monkeypatch):
    frame = pd.DataFrame({"Close": [1.0]})
    fetches(monkeypatch, frame)
    monkeypatch.setattr(dm, "add_indicators", lambda df: ("indicators", df))
    assert dm.load_data_for_backtest("BTCUSDT") == ("indicators", frame)
