"""NonKYC public client: offline, with a fake HTTP session. It must stay read-only and never invent a price."""
import os
import re
import subprocess
import sys

import pytest

from core.nonkyc_client import NonKYCError, NonKYCPublicClient, _allowed

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NOW = 1_795_240_800_000
HOUR = 3_600_000
MARKET = {"symbol": "BTC/USDT", "isActive": True, "isPaused": False, "pauseBuys": False, "pauseSells": False,
          "priceDecimals": 2, "quantityDecimals": 6, "minimumQuantity": 0.000015}
TICKER = {"ticker_id": "BTC_USDT", "last_price": "100", "target_volume": "5000", "bid": "99", "ask": "101"}
BOOK = {"bids": [{"price": "99", "quantity": "2"}], "asks": [{"price": "101", "quantity": "0.5"}]}


class Response:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        if self.body is ValueError:
            raise ValueError
        return self.body


class Session:
    trust_env = True

    def __init__(self, routes=None):
        self.routes, self.calls = routes or {}, []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        path = url.split("/api/v2", 1)[1]
        if path == "/market/getlist":
            return Response(self.routes.get(path, [MARKET]))
        if path == "/market/orderbook":
            return Response(self.routes.get(path, BOOK))
        if path.startswith("/ticker/"):
            return Response(self.routes.get("/ticker", TICKER))
        if path == "/tickers":
            return Response([TICKER])
        bars = [{"time": NOW - (3 - i) * HOUR, "open": 1, "high": 2, "low": 1, "close": 1.5, "volume": 3} for i in range(4)]
        return Response(self.routes.get(path, {"bars": bars}))


def client(routes=None):
    return NonKYCPublicClient(Session(routes))


def test_market_mapping_and_paused_market():
    c = client({"/market/getlist": [MARKET, dict(MARKET, symbol="ETH/USDT", isPaused=True)]})
    markets = c.get_markets()
    assert markets["BTCUSDT"].tradable and markets["BTCUSDT"].base_precision == 6
    assert not markets["ETHUSDT"].tradable
    assert c._symbol("BTCUSDT") == "BTC_USDT"


def test_quote_uses_real_bid_and_ask():
    q = client().get_quote("BTCUSDT")
    assert (q.bid, q.ask, q.max_buy_qty) == (99.0, 101.0, 0.5)


@pytest.mark.parametrize("bad", [{"bids": []}, {"asks": []}, {"bids": [{"price": "0", "quantity": "1"}]},
                                 {"bids": [{"price": "102", "quantity": "1"}]},
                                 {"asks": [{"price": "101", "quantity": "0"}]},
                                 {"asks": [{"price": "nan", "quantity": "1"}]}])
def test_bad_quote_is_refused(bad):
    with pytest.raises(NonKYCError):
        client({"/market/orderbook": dict(BOOK, **bad)}).get_quote("BTCUSDT")


def test_unfinished_candle_is_dropped():
    frame = client().get_klines("BTCUSDT", "1h", 10, now_ms=NOW + 10)
    assert frame["created_at"].max() == NOW - HOUR and len(frame) == 3


def test_unsupported_interval_is_refused_without_a_request():
    c = client()
    with pytest.raises(ValueError):
        c.get_klines("BTCUSDT", "1m")
    assert c.session.calls == []


@pytest.mark.parametrize("path", ["/createorder", "/balances", "/account/trades", "/getdepositaddress/BTC", "/ticker/../balances"])
def test_private_paths_are_refused_before_any_request(path):
    c = client()
    assert not _allowed(path)
    with pytest.raises(PermissionError):
        c._get(path)
    assert c.session.calls == []


def test_every_request_is_get_without_redirects_or_proxy():
    c = client()
    c.get_markets()
    c.get_quote("BTCUSDT")
    c.get_klines("BTCUSDT", "1h", 3, now_ms=NOW)
    assert c.session.trust_env is False and c.session.calls
    assert all(m == "GET" and k["allow_redirects"] is False for m, _, k in c.session.calls)


def test_client_source_has_no_credentials_or_order_code():
    text = open(os.path.join(APP, "core", "nonkyc_client.py"), encoding="utf-8").read().lower()
    for word in ("api_key", "secret", "hmac", "signature", "createorder", "cancelorder", ".post(", "withdraw"):
        assert word not in text


def test_production_selects_nonkyc_and_still_refuses_coinex(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "OF2_PAPER_DATA_VENUE"}
    env["OF2_STATE_DIR"] = str(tmp_path)                 # no saved selection: the default venue
    code = ("from core import venues\n"
            "print(venues.PAPER_DATA_VENUE, venues.active_venues(), venues.CORE_DATA_VENUE, venues.venue_status('coinex'))")
    out = subprocess.run([sys.executable, "-B", "-c", code], cwd=APP, env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert re.fullmatch(r"nonkyc \('nonkyc',\) coinex RETIRED\s*", out.stdout)
