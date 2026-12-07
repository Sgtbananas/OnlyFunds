"""Binance and NonKYC selection. Offline: fake clients, fake HTTP responses and temporary folders."""
import json
import os
from types import SimpleNamespace

import pandas as pd
import pytest

from core import binance_market_client as B
from core import core_data, venues
from core.coinex_client import klines_to_frame

DAY = 86_400_000
START = 1_700_006_400_000


class Response:
    status_code = 200

    def __init__(self, doc):
        self.doc = doc

    def json(self):
        return self.doc


class Session:
    trust_env = True

    def __init__(self, doc):
        self.doc, self.calls = doc, []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return Response(self.doc)


def symbol(name="BTCUSDT", status="TRADING", step="0.00001000", min_notional="5.00000000"):
    return {"symbol": name, "status": status, "baseAsset": name[:-4], "quoteAsset": "USDT", "isSpotTradingAllowed": True,
            "filters": [{"filterType": "PRICE_FILTER", "tickSize": "0.01000000"},
                        {"filterType": "LOT_SIZE", "stepSize": step, "minQty": step},
                        {"filterType": "NOTIONAL", "minNotional": min_notional}]}


class Exchange:
    def __init__(self, base):
        self.base, self.calls = base, 0

    def get_klines(self, pair, interval="1d", limit=10, **kwargs):
        self.calls += 1
        return klines_to_frame([{"created_at": START + i * DAY, "open": self.base + i, "high": self.base + i + 2,
                                 "low": self.base + i - 2, "close": self.base + i + 1, "volume": 10.0} for i in range(limit)])


@pytest.fixture
def selectable(tmp_path, monkeypatch):
    monkeypatch.delenv("OF2_PAPER_DATA_VENUE", raising=False)
    monkeypatch.setenv("OF2_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("OF2_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(venues, "PAPER_DATA_VENUE", "nonkyc")
    monkeypatch.setattr(venues, "ACTIVE_VENUES", ("nonkyc",))
    monkeypatch.setattr(core_data, "_client", None)
    monkeypatch.setattr(core_data, "_client_venue", None)
    return tmp_path


def test_selection_defaults_to_nonkyc_saves_and_refuses_bad_values(selectable):
    assert venues.saved_venue() == "nonkyc"
    assert venues.select_venue(" Binance ") == "binance"
    assert venues.saved_venue() == "binance" and venues.active_venues() == ("binance",)
    for bad in ("coinex", "okx", "", None):
        with pytest.raises(venues.VenueUnavailable):
            venues.select_venue(bad)
    assert venues.PAPER_DATA_VENUE == "binance"


def test_damaged_selection_is_refused_and_never_guessed(selectable):
    path = venues.selection_path()
    os.makedirs(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write("{broken")
    assert venues.saved_venue() == "unreadable"
    assert venues.sync_saved() is True and venues.active_venues() == ()
    with pytest.raises(venues.VenueUnavailable):
        venues.require_active(venues.PAPER_DATA_VENUE, "paper")


def test_environment_override_cannot_be_changed_by_saved_selection(selectable, monkeypatch):
    monkeypatch.setenv("OF2_PAPER_DATA_VENUE", "coinex")
    with pytest.raises(venues.VenueUnavailable):
        venues.select_venue("binance")
    assert venues.sync_saved() is False


def test_each_venue_gets_its_own_client(selectable, monkeypatch):
    made = []
    monkeypatch.setattr("core.nonkyc_client.NonKYCPublicClient", lambda: made.append("nonkyc") or SimpleNamespace(venue="nonkyc"))
    monkeypatch.setattr(B, "BinanceMarketClient", lambda: made.append("binance") or SimpleNamespace(venue="binance"))
    assert core_data.get_client().venue == "nonkyc"
    venues.select_venue("binance")
    assert core_data.get_client().venue == "binance"
    venues.select_venue("nonkyc")
    assert core_data.get_client().venue == "nonkyc" and made == ["nonkyc", "binance", "nonkyc"]


def test_candles_and_caches_never_mix_between_venues(selectable):
    non, bin_ = Exchange(70000.0), Exchange(60000.0)
    first = core_data.fetch_klines("BTCUSDT", "1d", 5, client=non)
    assert first.attrs["venue"] == "nonkyc" and first["Open"].iloc[0] == 70000.0
    venues.select_venue("binance")
    second = core_data.fetch_klines("BTCUSDT", "1d", 5, client=bin_)
    assert second.attrs["venue"] == "binance" and second["Open"].iloc[0] == 60000.0
    assert os.path.exists(selectable / "cache" / "nonkyc" / "BTCUSDT_1d.csv")
    assert os.path.exists(selectable / "cache" / "binance" / "BTCUSDT_1d.csv")
    assert core_data.load_cached("BTCUSDT", "1d")["Open"].iloc[0] == 60000.0
    venues.select_venue("nonkyc")
    cached = core_data.load_cached("BTCUSDT", "1d")
    assert cached["Open"].iloc[0] == 70000.0 and cached.attrs["venue"] == "nonkyc"


def test_ledgers_are_separate_and_a_wrong_venue_ledger_is_refused(selectable):
    root = str(selectable / "state")
    assert venues.paper_root(root) == root
    non_folder = os.path.join(root, "paper")
    venues.claim_ledger(non_folder)
    venues.select_venue("binance")
    assert venues.paper_root(root) == os.path.join(root, "venues", "binance")
    with pytest.raises(venues.VenueMismatch):
        venues.claim_ledger(non_folder)
    venues.claim_ledger(os.path.join(venues.paper_root(root), "paper"))


def test_binance_client_is_read_only_and_refuses_other_paths():
    client = B.BinanceMarketClient(Session({}))
    assert client.session.trust_env is False
    for path in ("/order", "/account", "/myTrades", "/userDataStream"):
        with pytest.raises(PermissionError):
            client._get(path)
    text = open(B.__file__, encoding="utf-8").read().lower()
    for word in ("api_key", "secret", "hmac", "signature", "createorder", "cancelorder", ".post(", "withdraw"):
        assert word not in text


def test_binance_markets_use_real_lot_precision_and_minimums():
    client = B.BinanceMarketClient(Session({"symbols": [symbol(), symbol("ETHUSDT", step="0.00010000", min_notional="7"),
                                                        symbol("OLDUSDT", status="BREAK"), {"symbol": "BADUSDT"}]}))
    markets = client.get_markets()
    assert markets["BTCUSDT"].base_precision == 5 and markets["ETHUSDT"].base_precision == 4
    assert markets["BTCUSDT"].tradable and not markets["OLDUSDT"].tradable and "BADUSDT" not in markets
    assert client.minimum_notional(["BTCUSDT"]) == 5.0 and client.minimum_notional(["BTCUSDT", "ETHUSDT"]) == 7.0


def test_binance_candles_drop_the_unfinished_candle():
    rows = [[START + i * DAY, "10", "12", "9", "11", "5", START + (i + 1) * DAY - 1, "55"] for i in range(3)]
    client = B.BinanceMarketClient(Session(rows))
    frame = client.get_klines("BTCUSDT", "1d", limit=5, now_ms=START + 2 * DAY + 1000)
    assert len(frame) == 2 and frame["created_at"].iloc[-1] == START + DAY and frame["Value"].iloc[0] == 55.0


@pytest.mark.parametrize("book", [{"bids": [], "asks": [["2", "1"]]}, {"bids": [["3", "1"]], "asks": [["2", "1"]]}, {"bids": [["1", "1"]]}])
def test_binance_missing_or_crossed_book_is_refused(book):
    with pytest.raises(B.BinanceMarketError):
        B.BinanceMarketClient(Session(book)).get_quote("BTCUSDT")


def test_binance_quote_uses_best_bid_and_ask():
    quote = B.BinanceMarketClient(Session({"bids": [["99", "2"]], "asks": [["100", "3"]]})).get_quote("BTCUSDT")
    assert (quote.bid, quote.ask, quote.max_buy_qty) == (99.0, 100.0, 3.0)


def test_paper_order_minimum_uses_the_selected_venue(selectable, monkeypatch):
    venues.select_venue("binance")
    monkeypatch.setattr(core_data, "_client", SimpleNamespace(minimum_notional=lambda pairs=None: 7.0))
    monkeypatch.setattr(core_data, "_client_venue", "binance")
    assert core_data.venue_min_notional(1.0, ["BTCUSDT"]) == 7.0
    monkeypatch.setattr(core_data, "_client", SimpleNamespace(minimum_notional=lambda pairs=None: 1 / 0))
    assert core_data.venue_min_notional(1.0, ["BTCUSDT"]) == B.DEFAULT_MIN_NOTIONAL
    assert core_data.venue_min_notional(9.0, ["BTCUSDT"]) == 9.0


def test_saved_selection_file_is_small_and_contains_no_credentials(selectable):
    venues.select_venue("binance")
    with open(venues.selection_path(), encoding="utf-8") as f:
        doc = json.load(f)
    assert doc == {"schema": 1, "venue": "binance", "mode": "paper"}


@pytest.mark.parametrize("fetch_fails", [False, True])
def test_inflight_candle_request_keeps_its_venue_when_another_session_switches(selectable, fetch_fails):
    import threading

    started, release = threading.Event(), threading.Event()
    error, result = [], []

    class WaitingExchange(Exchange):
        venue = "nonkyc"

        def get_klines(self, *args, **kwargs):
            started.set()
            if not release.wait(5):
                raise AssertionError("The selector never released the waiting response")
            if fetch_fails:
                raise RuntimeError("Transient venue failure")
            return super().get_klines(*args, **kwargs)

    venues.select_venue("binance")
    core_data.save_data(Exchange(60000).get_klines("BTCUSDT", limit=5), "BTCUSDT", "1d")
    venues.select_venue("nonkyc")
    core_data.save_data(Exchange(69000).get_klines("BTCUSDT", limit=5), "BTCUSDT", "1d")

    def request():
        try:
            result.append(core_data.fetch_klines("BTCUSDT", "1d", 5, client=WaitingExchange(70000)))
        except Exception as exc:
            error.append(exc)

    thread = threading.Thread(target=request)
    thread.start()
    try:
        assert started.wait(5)
        venues.select_venue("binance")
    finally:
        release.set()
        thread.join(6)
    assert not thread.is_alive() and not error
    frame = result[0]
    assert frame.attrs["venue"] == "nonkyc"
    assert frame.attrs["source"] == ("cache" if fetch_fails else "exchange")
    assert frame["Open"].iloc[0] == (69000 if fetch_fails else 70000)
    assert core_data.load_cached("BTCUSDT", "1d")["Open"].iloc[0] == 60000
    assert core_data.load_cached("BTCUSDT", "1d", venue="nonkyc")["Open"].iloc[0] == (69000 if fetch_fails else 70000)


def test_candle_client_and_response_cannot_claim_another_venue(selectable):
    class WrongClient(Exchange):
        venue = "binance"

    with pytest.raises(venues.VenueMismatch):
        core_data.fetch_klines("BTCUSDT", "1d", 5, client=WrongClient(70000), venue="nonkyc")

    class WrongResponse(Exchange):
        venue = "nonkyc"

        def get_klines(self, *args, **kwargs):
            frame = super().get_klines(*args, **kwargs)
            frame.attrs["venue"] = "binance"
            return frame

    core_data.save_data(Exchange(69000).get_klines("BTCUSDT", limit=5), "BTCUSDT", "1d")
    with pytest.raises(venues.VenueMismatch):
        core_data.fetch_klines("BTCUSDT", "1d", 5, client=WrongResponse(70000), venue="nonkyc")


def test_client_construction_returns_the_requested_source_when_selection_changes(selectable, monkeypatch):
    def construct_nonkyc():
        venues.select_venue("binance")
        return SimpleNamespace(venue="nonkyc")

    monkeypatch.setattr("core.nonkyc_client.NonKYCPublicClient", construct_nonkyc)
    monkeypatch.setattr(B, "BinanceMarketClient", lambda: SimpleNamespace(venue="binance"))
    assert core_data.get_client("nonkyc").venue == "nonkyc"
    assert core_data.get_client("binance").venue == "binance"


def test_streamlit_candle_cache_dispatch_uses_its_cache_key(selectable):
    import ast
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "main.py"
    node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(n, ast.FunctionDef) and n.name == "_cached_klines")
    node.decorator_list = []
    calls = []

    def fetch(pair, interval, limit, *, venue):
        calls.append(venue)
        frame = Exchange(70000 if venue == "nonkyc" else 60000).get_klines(pair, interval, limit)
        frame.attrs.update(venue=venue, source="exchange")
        return frame

    namespace = {"pd": pd, "fetch_klines": fetch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    venues.select_venue("binance")
    frame, source, error = namespace["_cached_klines"]("BTCUSDT", "1d", 5, "nonkyc")
    assert not error and source == "exchange" and frame["Open"].iloc[0] == 70000
    assert calls == ["nonkyc"] and frame.attrs["venue"] == "nonkyc"


def test_headless_paper_reader_and_ledger_keep_the_starting_venue(selectable, monkeypatch):
    import importlib
    import run_paper

    class ChangingExchange(Exchange):
        venue = "nonkyc"

        def get_markets(self):
            venues.select_venue("binance")
            return {}

        def get_ticker(self, pair):
            return {"last": "70000"}

        def get_quote(self, pair):
            return SimpleNamespace(bid=69999, ask=70001)

    client = ChangingExchange(70000)
    monkeypatch.setattr(core_data, "_client", client)
    monkeypatch.setattr(core_data, "_client_venue", "nonkyc")
    runner = importlib.reload(run_paper)
    captured = {}

    class RecordingTrader:
        def __init__(self, settings, folder, **kwargs):
            captured.update(folder=folder, candles=kwargs["data_fn"], price=kwargs["price_fn"], quote=kwargs["quote_fn"])

        def step(self, pairs):
            return []

        def reconcile(self):
            return []

        def metrics(self):
            return {"equity": 50, "total_return_pct": 0, "equity_reliable": True, "open_positions": 0, "trades": 0}

    monkeypatch.setattr(runner, "PaperTrader", RecordingTrader)
    assert runner.main(["--pairs", "BTCUSDT", "--steps", "1"]) == 0
    assert venues.PAPER_DATA_VENUE == "binance"
    assert captured["folder"] == str(selectable / "state" / "paper")
    owner = json.load(open(os.path.join(captured["folder"], "market_venue.json"), encoding="utf-8"))
    assert owner["venue"] == "nonkyc"
    assert captured["candles"]("BTCUSDT", "1d", 5).attrs["venue"] == "nonkyc"
    assert captured["price"]("BTCUSDT") == 70000
    assert captured["quote"]("BTCUSDT").bid == 69999
