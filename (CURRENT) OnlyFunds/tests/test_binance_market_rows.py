"""Binance /exchangeInfo rows and /ticker/price replies are checked before use. Offline."""
import logging
import math

import pytest

from core import binance_market_client as B


def symbol(name="BTCUSDT", min_qty="0.00001", notional="5", **changes):
    row = {"symbol": name, "status": "TRADING", "baseAsset": name[:-4], "quoteAsset": "USDT", "isSpotTradingAllowed": True,
           "filters": [{"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                       {"filterType": "LOT_SIZE", "stepSize": "0.00001", "minQty": min_qty},
                       {"filterType": "NOTIONAL", "minNotional": notional}]}
    row.update(changes)
    return {k: v for k, v in row.items() if v is not ...}


def client(reply):
    c = B.BinanceMarketClient()
    c._get = lambda path, params=None: reply
    return c


@pytest.mark.parametrize("bad, reason", [
    (symbol("BADUSDT", notional="NaN"), "minNotional"), (symbol("BADUSDT", notional="inf"), "minNotional"),
    (symbol("BADUSDT", notional=True), "minNotional"), (symbol("BADUSDT", notional="-1"), "minNotional"),
    (symbol("BADUSDT", min_qty="NaN"), "minQty"), (symbol("BADUSDT", min_qty="-1"), "minQty"),
    (symbol("BADUSDT", min_qty=True), "minQty"), (symbol("BADUSDT", min_qty=10 ** 400), "minQty"),
    (symbol("BADUSDT", symbol=None), "symbol"), (symbol("BADUSDT", symbol=" "), "symbol"),
    (symbol("BADUSDT", baseAsset=None), "baseAsset"), (symbol("BADUSDT", quoteAsset=""), "quoteAsset"),
    (symbol("BADUSDT", quoteAsset=...), "quoteAsset"), ("not a row", "row 1"),
])
def test_malformed_market_rows_are_skipped_and_the_reason_is_logged(bad, reason, caplog):
    c = client({"symbols": [symbol(), bad]})
    with caplog.at_level(logging.WARNING):
        assert set(c.get_markets()) == {"BTCUSDT"}
    assert math.isfinite(c.minimum_notional())
    assert "1 of 2 row(s)" in caplog.text and reason in caplog.text


@pytest.mark.parametrize("notional, expected", [(None, B.DEFAULT_MIN_NOTIONAL), (0, 0.0), ("0", 0.0), ("7.5", 7.5)])
def test_only_an_absent_minimum_gets_the_default(notional, expected, caplog):
    c = client({"symbols": [symbol(notional=notional)]})
    assert c.minimum_notional(["BTCUSDT"]) == expected and c.get_markets()["BTCUSDT"].tradable
    assert not caplog.records


def test_no_usable_market_is_an_error():
    with pytest.raises(B.BinanceMarketError, match="no markets"):
        client({"symbols": [symbol(symbol=None)]}).get_markets()


@pytest.mark.parametrize("reply", [
    {"symbol": "BTCUSDT", "price": True}, {"symbol": "BTCUSDT", "price": 10 ** 400}, {"symbol": "ETHUSDT", "price": "3000"},
    {"price": "3000"}, {"symbol": "BTCUSDT"}, {"symbol": "BTCUSDT", "price": "nan"}, {"symbol": "BTCUSDT", "price": "0"},
    {"symbol": "BTCUSDT", "price": "-1"}, [], None,
])
def test_unusable_single_price_is_refused_with_the_market_named(reply):
    with pytest.raises(B.BinanceMarketError, match="get_ticker.*BTCUSDT"):
        client(reply).get_ticker("BTCUSDT")


def test_a_good_price_keeps_the_venue_string():
    assert client({"symbol": "BTCUSDT", "price": "64000.10"}).get_ticker("BTCUSDT") == {"market": "BTCUSDT", "last": "64000.10"}
