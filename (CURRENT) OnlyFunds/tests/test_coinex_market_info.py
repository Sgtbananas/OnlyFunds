"""CoinEx /spot/market rows: zero fees are kept; missing or malformed numbers are refused, never defaulted."""
import logging

import pytest

from core import coinex_client as cx
from tests.test_coinex_client import MARKET, client, ok


@pytest.mark.parametrize("zero", [0, 0.0, "0"])
def test_zero_fee_rates_are_kept(zero):
    info = cx.MarketInfo.from_api({**MARKET, "maker_fee_rate": zero, "taker_fee_rate": zero})
    assert info.maker_fee_rate == 0.0 and info.taker_fee_rate == 0.0


@pytest.mark.parametrize("field", ["base_ccy_precision", "quote_ccy_precision", "min_amount", "maker_fee_rate", "taker_fee_rate"])
@pytest.mark.parametrize("bad", [..., None, "", "abc", "nan", float("inf"), True, -1, []])
def test_missing_or_malformed_numbers_name_the_market_and_field(field, bad):
    row = {k: v for k, v in {**MARKET, field: bad}.items() if v is not ...}
    with pytest.raises(ValueError, match=f"from_api.*BTCUSDT.*{field}"):
        cx.MarketInfo.from_api(row)


@pytest.mark.parametrize("bad", [2.5, 31])
def test_precision_must_be_a_sensible_whole_number(bad):
    with pytest.raises(ValueError, match="base_ccy_precision"):
        cx.MarketInfo.from_api({**MARKET, "base_ccy_precision": bad})


@pytest.mark.parametrize("bad", [{**MARKET, "market": "ETHUSDT", "maker_fee_rate": None}, {"base_ccy": "ETH"}, "text"])
def test_a_bad_market_row_is_skipped_and_logged_without_losing_the_rest(bad, caplog):
    with caplog.at_level(logging.WARNING):
        assert set(client([ok([MARKET, bad])]).get_markets()) == {"BTCUSDT"}
    assert "skipped 1 of 2" in caplog.text and "row 1" in caplog.text


@pytest.mark.parametrize("data", [[{**MARKET, "min_amount": "x"}], {"market": "BTCUSDT"}])
def test_a_market_list_with_nothing_usable_is_an_error(data):
    with pytest.raises(cx.CoinExError, match="get_markets"):
        client([ok(data)]).get_markets()
