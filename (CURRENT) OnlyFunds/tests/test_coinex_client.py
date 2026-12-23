"""CoinEx client tests. All HTTP is mocked: nothing reaches the network."""
import hashlib
import hmac
import json

import pytest
import requests

from core import coinex_client as cx


class FakeResp:
    def __init__(self, payload=None, status=200, text=None):
        self.status_code = status
        self._payload = payload
        self.text = text if text is not None else json.dumps(payload)

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, data=None, headers=None, timeout=None):
        self.calls.append({"method": method, "url": url, "data": data, "headers": headers})
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def ok(data):
    return FakeResp({"code": 0, "data": data, "message": "OK"})


MARKET = {"market": "BTCUSDT", "base_ccy": "BTC", "quote_ccy": "USDT", "base_ccy_precision": 8,
          "quote_ccy_precision": 2, "min_amount": "0.0005", "maker_fee_rate": "0.002", "taker_fee_rate": "0.002",
          "status": "online", "is_api_trading_available": True}


def client(responses, **kw):
    kw.setdefault("api_key", "KEY")
    kw.setdefault("api_secret", "SECRET")
    synced = kw.pop("synced", True)
    c = cx.CoinExClient(session=FakeSession(responses), min_interval=0, backoff=0, **kw)
    if synced:
        c.time_offset_ms = 0  # most tests are not about clock sync
    return c


@pytest.fixture
def unlocked(monkeypatch):
    """Test-only: lift the global lock so the mocked order body can be checked. The session is fake; nothing is sent."""
    from core import trade_execution
    monkeypatch.setattr(trade_execution, "LIVE_TRADING_LOCKED", False)


def test_signature_matches_documented_construction(monkeypatch):
    monkeypatch.setattr(cx.time, "time", lambda: 1700490703.564)
    c = client([ok([{"ccy": "USDT", "available": "10.5", "frozen": "1"}])])
    bal = c.get_spot_balance()
    assert bal == {"USDT": {"available": 10.5, "frozen": 1.0}}
    call = c.session.calls[0]
    h = call["headers"]
    assert call["url"] == "https://api.coinex.com/v2/assets/spot/balance"
    assert h["X-COINEX-KEY"] == "KEY" and h["X-COINEX-TIMESTAMP"] == "1700490703564"
    expected = hmac.new(b"SECRET", b"GET/v2/assets/spot/balance1700490703564", hashlib.sha256).hexdigest()
    assert h["X-COINEX-SIGN"] == expected and len(expected) == 64


def test_signature_includes_query_and_body():
    s = cx.sign_request("s", "post", "/v2/spot/order?x=1", '{"a":1}', "123")
    assert s == hmac.new(b"s", b'POST/v2/spot/order?x=1{"a":1}123', hashlib.sha256).hexdigest()


def test_signed_request_without_credentials_fails():
    c = cx.CoinExClient(api_key="", api_secret="", session=FakeSession([]), min_interval=0)
    with pytest.raises(cx.CoinExAuthError):
        c.get_spot_balance()
    assert c.session.calls == []


def test_secrets_never_in_repr():
    c = client([])
    assert "SECRET" not in repr(c) and "KEY" not in repr(c)


def test_klines_parsed_sorted_and_unclosed_dropped():
    rows = [{"market": "BTCUSDT", "created_at": t, "open": "1", "high": "2", "low": "0.5", "close": "1.5",
             "volume": "3", "value": "4"} for t in (600_000, 0, 300_000)]
    c = client([ok(rows)])
    df = c.get_klines("BTCUSDT", "5m", limit=3, now_ms=700_000)  # the 600000 candle closes at 900000
    assert list(df["created_at"]) == [0, 300_000]
    assert df["Close"].dtype == float
    url = c.session.calls[0]["url"]
    assert "period=5min" in url and "limit=3" in url and "market=BTCUSDT" in url


def test_kline_limit_clamped_and_interval_validated():
    c = client([ok([])])
    c.get_klines("BTCUSDT", "1h", limit=5000)
    assert "limit=1000" in c.session.calls[0]["url"]
    with pytest.raises(ValueError):
        c.get_klines("BTCUSDT", "7m")


def test_error_codes_mapped():
    with pytest.raises(cx.CoinExAuthError):
        client([FakeResp({"code": 4006, "message": "sig"})]).get_spot_balance()
    with pytest.raises(cx.CoinExError) as e:
        client([FakeResp({"code": 3639, "message": "bad"})]).get_tickers()
    assert e.value.code == 3639
    with pytest.raises(cx.CoinExError):
        client([FakeResp(None, status=502, text="gateway")] * 3).get_tickers()


def test_rate_limit_and_busy_are_retried():
    c = client([FakeResp({"code": 4213, "message": "too frequent"}), FakeResp({"code": 3008, "message": "busy"}),
                ok([{"market": "BTCUSDT", "last": "1"}])])
    assert c.get_tickers() == [{"market": "BTCUSDT", "last": "1"}]
    assert len(c.session.calls) == 3


def test_network_errors_retried_then_raised():
    c = client([requests.ConnectionError("down")] * 3)
    with pytest.raises(cx.CoinExNetworkError):
        c.get_markets()
    assert len(c.session.calls) == 3


def test_market_info_precision():
    c = client([ok([MARKET])])
    m = c.get_market("BTCUSDT")
    assert m.tradable and m.min_amount == 0.0005
    assert m.floor_amount(0.123456789) == 0.12345678
    assert m.round_price(101.239) == 101.24
    with pytest.raises(cx.CoinExError):
        c.get_market("NOPEUSDT")


def test_trading_locked_by_default():
    c = client([])
    with pytest.raises(cx.TradingLockedError):
        c.place_order("BTCUSDT", "buy", "market", 10)
    with pytest.raises(cx.TradingLockedError):
        c.cancel_order("BTCUSDT", 1)
    assert c.session.calls == []


def test_global_lock_overrides_allow_trading():
    """allow_trading=True alone cannot place or cancel an order while LIVE_TRADING_LOCKED is True."""
    from core import trade_execution
    assert trade_execution.LIVE_TRADING_LOCKED is True and cx.live_trading_locked()
    c = client([ok([MARKET]), ok({"order_id": 1})], allow_trading=True)
    with pytest.raises(cx.TradingLockedError, match="LIVE_TRADING_LOCKED"):
        c.place_order("BTCUSDT", "buy", "market", 10)
    with pytest.raises(cx.TradingLockedError):
        c.cancel_order("BTCUSDT", 1)
    assert c.session.calls == []


def test_non_get_requests_refused_while_locked():
    """The private request path cannot be used to reach the order endpoints either."""
    c = client([ok({"order_id": 1})] * 2, allow_trading=True)
    for path in ("/spot/order", "/spot/cancel-order"):
        with pytest.raises(cx.TradingLockedError):
            c._request("POST", path, body={"market": "BTCUSDT"}, signed=True)
    assert c.session.calls == []


def test_lock_fails_closed_if_unreadable(monkeypatch):
    from core import trade_execution
    monkeypatch.delattr(trade_execution, "LIVE_TRADING_LOCKED")
    assert cx.live_trading_locked() is True


def test_order_request_shape_when_unlocked_in_test_only(unlocked):
    """Mocked: verifies the documented body; no request leaves the process."""
    c = client([ok([MARKET]), ok({"order_id": 13400, "market": "BTCUSDT"})], allow_trading=True)
    res = c.place_order("BTCUSDT", "buy", "limit", 0.001, price=10000.123, client_id="of2-abc")
    assert res["order_id"] == 13400
    call = c.session.calls[1]
    assert call["method"] == "POST" and call["url"].endswith("/v2/spot/order")
    body = json.loads(call["data"])
    assert body == {"market": "BTCUSDT", "market_type": "SPOT", "side": "buy", "type": "limit",
                    "amount": "0.001", "price": "10000.12", "client_id": "of2-abc"}


def test_order_network_failure_is_not_retried(unlocked):
    c = client([ok([MARKET]), requests.Timeout("t"), ok({})], allow_trading=True)
    with pytest.raises(cx.OrderStateUnknown):
        c.place_order("BTCUSDT", "sell", "market", 0.001, client_id="of2-x")
    assert len(c.session.calls) == 2  # markets + exactly one order attempt


def test_order_validation(unlocked):
    c = client([ok([MARKET])], allow_trading=True)
    with pytest.raises(ValueError):
        c.place_order("BTCUSDT", "hold", "market", 1)
    with pytest.raises(ValueError):
        c.place_order("BTCUSDT", "buy", "limit", 1)


BAD_NUMBERS = [0, -1, -10, float("nan"), float("inf"), float("-inf"), 10 ** 400, "1", None, True]


def assert_refused(caplog, exc, field):
    text = str(exc.value)
    assert "CoinExClient.place_order" in text and "BTCUSDT" in text and field in text and "not sent" in text
    assert [r.getMessage() for r in caplog.records if r.levelname == "ERROR"] == [text]


@pytest.mark.parametrize("ccy", ["USDT", "BTC", None])
@pytest.mark.parametrize("amount", BAD_NUMBERS, ids=lambda v: repr(v)[:12])
def test_order_refuses_a_bad_amount_before_any_request(unlocked, caplog, amount, ccy):
    c = client([], allow_trading=True)
    with pytest.raises(ValueError) as e:
        c.place_order("BTCUSDT", "buy", "market", amount, ccy=ccy)
    assert_refused(caplog, e, "amount")
    assert c.session.calls == []


@pytest.mark.parametrize("order_type", ["limit", "market"])
@pytest.mark.parametrize("price", [p for p in BAD_NUMBERS if p is not None], ids=lambda v: repr(v)[:12])
def test_order_refuses_a_bad_price_before_any_request(unlocked, caplog, price, order_type):
    c = client([], allow_trading=True)
    with pytest.raises(ValueError) as e:
        c.place_order("BTCUSDT", "buy", order_type, 0.001, price=price)
    assert_refused(caplog, e, "price")
    assert c.session.calls == []


@pytest.mark.parametrize("ccy", ["ETH", "usdt", ""])
def test_order_refuses_an_unknown_currency(unlocked, caplog, ccy):
    c = client([ok([MARKET])], allow_trading=True)
    with pytest.raises(ValueError) as e:
        c.place_order("BTCUSDT", "buy", "market", 10, ccy=ccy)
    assert_refused(caplog, e, "ccy")
    assert [call["method"] for call in c.session.calls] == ["GET"]      # the market lookup only


def test_order_refuses_a_price_that_rounds_to_zero(unlocked, caplog):
    c = client([ok([MARKET])], allow_trading=True)
    with pytest.raises(ValueError) as e:
        c.place_order("BTCUSDT", "buy", "limit", 0.001, price=0.004)
    assert_refused(caplog, e, "rounds to zero")
    assert [call["method"] for call in c.session.calls] == ["GET"]


@pytest.mark.parametrize("ccy, amount, sent", [("USDT", 10, "10"), ("USDT", 10.5, "10.5"), ("BTC", 0.001, "0.001")])
def test_valid_order_with_a_currency_is_still_sent(unlocked, ccy, amount, sent):
    c = client([ok([MARKET]), ok({"order_id": 1})], allow_trading=True)
    c.place_order("BTCUSDT", "buy", "market", amount, ccy=ccy)
    assert json.loads(c.session.calls[1]["data"]) == {"market": "BTCUSDT", "market_type": "SPOT", "side": "buy",
                                                      "type": "market", "amount": sent, "ccy": ccy}


def test_top_usdt_markets_ranks_by_quote_volume():
    markets = [MARKET, {**MARKET, "market": "ETHUSDT", "base_ccy": "ETH"},
               {**MARKET, "market": "ETHBTC", "base_ccy": "ETH", "quote_ccy": "BTC"},
               {**MARKET, "market": "BTC3LUSDT", "base_ccy": "BTC3L"},
               {**MARKET, "market": "OFFUSDT", "base_ccy": "OFF", "status": "counting_down"}]
    tickers = [{"market": "BTCUSDT", "value": "100"}, {"market": "ETHUSDT", "value": "500"},
               {"market": "ETHBTC", "value": "9999"}, {"market": "BTC3LUSDT", "value": "9999"},
               {"market": "OFFUSDT", "value": "9999"}]
    c = client([ok(markets), ok(tickers)])
    assert cx.top_usdt_markets(c, limit=5) == ["ETHUSDT", "BTCUSDT"]


def test_depth_limit_validated():
    with pytest.raises(ValueError):
        client([]).get_depth("BTCUSDT", limit=7)


def test_format_decimal():
    assert cx.format_decimal(0.00010000) == "0.0001"
    assert cx.format_decimal(5.0) == "5"
    assert cx.format_decimal(10000.12) == "10000.12"
    assert cx.format_decimal(1e-05) == "0.00001"
    assert cx.format_decimal(0.1 + 0.2) == "0.30000000000000004"  # exact float value, never rounded up


def test_order_amount_floored_and_minimum_enforced(unlocked):
    c = client([ok([MARKET]), ok({"order_id": 1})], allow_trading=True)
    c.place_order("BTCUSDT", "sell", "market", 0.0012345678912)
    assert json.loads(c.session.calls[1]["data"])["amount"] == "0.00123456"
    c2 = client([ok([MARKET])], allow_trading=True)
    with pytest.raises(cx.CoinExError):
        c2.place_order("BTCUSDT", "sell", "market", 0.0001)
    assert len(c2.session.calls) == 1


def test_gateway_html_error_is_readable():
    html = "<html><head><title>503 Service Temporarily Unavailable</title></head><body>x</body></html>"
    with pytest.raises(cx.CoinExError) as e:
        client([FakeResp(None, status=503, text=html)] * 3).get_markets()
    assert "503 Service Temporarily Unavailable" in str(e.value) and "<html>" not in str(e.value)


def test_time_sync_offsets_signed_timestamps(monkeypatch):
    monkeypatch.setattr(cx.time, "time", lambda: 1000.0)
    c = client([ok({"timestamp": 1_000_000 + 3_000}), ok([])], synced=False)  # server 3 s ahead
    c.get_spot_balance()
    assert c.time_offset_ms == 3000
    assert c.session.calls[0]["url"].endswith("/v2/time")
    assert c.session.calls[1]["headers"]["X-COINEX-TIMESTAMP"] == str(1_000_000 + 3_000)


def test_time_sync_failure_falls_back_to_local_clock():
    c = client([FakeResp({"code": 4001, "message": "down"})] * 3 + [ok([])], synced=False)
    c.get_spot_balance()
    assert c.time_offset_ms == 0


def test_reconciliation_queries_are_signed_and_shaped():
    c = client([ok([{"order_id": 1, "client_id": "of2-a"}]), ok([])])
    c.time_offset_ms = 0
    assert c.get_pending_orders("BTCUSDT", client_id="of2-a")[0]["order_id"] == 1
    url = c.session.calls[0]["url"]
    assert "/v2/spot/pending-order?" in url and "client_id=of2-a" in url and "market_type=SPOT" in url
    assert "X-COINEX-SIGN" in c.session.calls[0]["headers"]
    c.get_finished_orders("BTCUSDT")
    assert "/v2/spot/finished-order?" in c.session.calls[1]["url"]


def balance_row(**changes):
    return {**{"ccy": "USDT", "available": "10.5", "frozen": "1"}, **changes}


def balance_row_without(field):
    return {k: v for k, v in balance_row().items() if k != field}


def assert_balance_refused(caplog, data, *parts):
    c = client([ok(data)])
    with pytest.raises(cx.CoinExError) as e:
        c.get_spot_balance()
    text = e.value.message
    assert text.startswith("core.coinex_client.CoinExClient.get_spot_balance: ")
    for part in parts:
        assert part in text
    assert [r.getMessage() for r in caplog.records if r.levelname == "ERROR"] == [text]
    assert len(c.session.calls) == 1        # a malformed reply is not retried


def test_balance_accepts_text_and_numeric_amounts_and_an_empty_list():
    rows = [balance_row(), balance_row(ccy="BTC", available=0, frozen=0.25), balance_row(ccy="X", available="1e-8")]
    assert client([ok(rows)]).get_spot_balance() == {
        "USDT": {"available": 10.5, "frozen": 1.0}, "BTC": {"available": 0.0, "frozen": 0.25},
        "X": {"available": 1e-8, "frozen": 1.0}}
    assert client([ok([])]).get_spot_balance() == {}


@pytest.mark.parametrize("data", [None, {}, balance_row(), "", "USDT", 0, False])
def test_balance_refuses_a_payload_that_is_not_a_list(caplog, data):
    assert_balance_refused(caplog, data, "expected a list")


@pytest.mark.parametrize("row", [None, "USDT", ["USDT", "1", "0"], 5])
def test_balance_refuses_a_row_that_is_not_an_object(caplog, row):
    assert_balance_refused(caplog, [balance_row(), row], "row 1", "expected an object")


@pytest.mark.parametrize("row", [balance_row_without("ccy")] + [balance_row(ccy=c) for c in (None, "", "  ", 7, ["USDT"])])
def test_balance_refuses_a_missing_or_unusable_currency(caplog, row):
    assert_balance_refused(caplog, [row], "row 0", "ccy")


def test_balance_refuses_a_repeated_currency(caplog):
    assert_balance_refused(caplog, [balance_row(), balance_row(available="99")], "row 1", "'USDT'", "repeats")


@pytest.mark.parametrize("field", ["available", "frozen"])
def test_balance_refuses_a_missing_amount(caplog, field):
    assert_balance_refused(caplog, [balance_row_without(field)], "row 0", "'USDT'", f"{field} is missing")


@pytest.mark.parametrize("field", ["available", "frozen"])
@pytest.mark.parametrize("value, problem", [
    (None, "not a number"), (True, "not a number"), ([], "not a number"), ("", "not a plain decimal"),
    ("abc", "not a plain decimal"), ("1_000", "not a plain decimal"), ("nan", "not finite"), ("inf", "not finite"),
    (float("nan"), "not finite"), (float("inf"), "not finite"), (10 ** 400, "not finite"), ("-0.1", "negative"),
    (-1, "negative")])
def test_balance_refuses_an_unusable_amount(caplog, field, value, problem):
    assert_balance_refused(caplog, [balance_row(**{field: value})], "row 0", "'USDT'", field, problem)


def test_balance_timeout_is_a_network_error():
    c = client([requests.Timeout("t")] * 3)
    with pytest.raises(cx.CoinExNetworkError):
        c.get_spot_balance()
    assert len(c.session.calls) == 3
