"""CoinEx retired from active venue options: active list, stale explicit selections, fail-closed entry points.

Everything is offline with isolated state: the exchange client and HTTP layer are made to fail loudly if touched, and
the subprocess test loads the network guard (or blocks the network itself) first."""
import importlib
import json
import os
import re
import subprocess
import sys
import textwrap

import pandas as pd
import pytest
import requests

from core import coinex_client as cx
from core import core_data
from core import data_manager
from core import venues
from scripts import Optuna_tune, auto_tuner, backtest_suite, continuous_learning, walk_forward_backtest
from utils import helpers

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS = {"auto_tuner": auto_tuner, "backtest_suite": backtest_suite, "continuous_learning": continuous_learning,
           "walk_forward_backtest": walk_forward_backtest, "Optuna_tune": Optuna_tune}


def _load_by_path(name, rel):
    """Import a module that is not in a package. Done at collection time, before any fixture patches
    core_data, so the module binds the real fetch_klines (a module imported while it is patched would keep the
    patched function for every later test)."""
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location(f"_venue_test_{name}", os.path.join(APP, rel))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except ImportError:  # optional dependency (websockets / optuna) missing
        return None


historical = _load_by_path("historical", "data/historical/historical.py")
walkforward_optuna = _load_by_path("walkforward_optuna", "legacy/walkforward_optuna.py")

PRELUDE = textwrap.dedent(f"""
    import os, sys
    sys.path.insert(0, {APP!r})
    try:
        import of2_net_guard  # records and blocks external network, as in the parent test run
    except ImportError:
        import socket
        def _blocked(*a, **k):
            raise OSError("network blocked in venue-retirement test subprocess")
        socket.socket.connect = _blocked
        socket.getaddrinfo = _blocked
""")


@pytest.fixture
def no_exchange(tmp_path, monkeypatch):
    """Isolated state and cache; any exchange client, HTTP request or candle fetch fails the test."""
    monkeypatch.setenv("OF2_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("OF2_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(requests.Session, "request",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used")))
    monkeypatch.setattr(cx.CoinExClient, "__init__",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("CoinEx client created")))
    monkeypatch.setattr(core_data, "fetch_klines",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("candles fetched")))
    core_data._client = None
    yield tmp_path
    core_data._client = None


def _files(path):
    return sorted(os.path.relpath(os.path.join(d, f), str(path)) for d, _, fs in os.walk(str(path)) for f in fs)


# ============================================================================ active options
def test_no_venue_is_active_and_no_substitute_was_added():
    assert venues.active_venues() == () and venues.ACTIVE_VENUES == ()
    assert set(venues.RETIRED_VENUES) == {"coinex"}
    assert venues.CORE_DATA_VENUE == "coinex"


@pytest.mark.parametrize("selection", ["coinex", "CoinEx", " COINEX ", "coinex\n", "\tCoinEx"])
def test_a_stale_explicit_coinex_selection_fails_closed_with_the_reason(selection):
    assert venues.venue_status(selection) == "RETIRED"
    with pytest.raises(venues.VenueRetired) as e:
        venues.require_active(selection, "a test")
    msg = str(e.value)
    assert e.value.status == "RETIRED" and e.value.venue == "coinex"
    assert "retired" in msg and "2026-09-29" in msg and "D-14" in msg and "for a test" in msg
    assert "nothing switches to another exchange" in msg


@pytest.mark.parametrize("selection", ["binance", "okx", "kraken", "independent reserve", "coinex2"])
def test_other_names_are_refused_and_never_substituted(selection):
    assert venues.venue_status(selection) == "UNKNOWN"
    with pytest.raises(venues.VenueUnavailable) as e:
        venues.require_active(selection)
    assert not isinstance(e.value, venues.VenueRetired)
    assert e.value.venue == selection and "not an active venue" in str(e.value)
    assert "no active venue" in str(e.value)


@pytest.mark.parametrize("selection", [None, "", "   ", 0, 1, [], {}, ["coinex"], b"coinex"])
def test_empty_or_unreadable_selections_are_refused(selection):
    assert venues.venue_status(selection) == "NONE_SELECTED"
    with pytest.raises(venues.VenueUnavailable) as e:
        venues.require_active(selection)
    assert e.value.status == "NONE_SELECTED" and e.value.venue is None


def test_require_active_never_returns_a_different_venue(monkeypatch):
    monkeypatch.setattr(venues, "ACTIVE_VENUES", ("examplevenue",))  # hypothetical future active venue
    assert venues.require_active(" ExampleVenue ") == "examplevenue"
    with pytest.raises(venues.VenueRetired):
        venues.require_active("coinex")  # still refused, not redirected to the active one
    with pytest.raises(venues.VenueUnavailable):
        venues.require_active(None)  # no default is picked


def test_refusal_line_names_the_status_and_reason():
    with pytest.raises(venues.VenueRetired) as e:
        venues.require_active("coinex", "x")
    line = venues.refusal_line(e.value)
    assert line.startswith("VENUE UNAVAILABLE (RETIRED): Refused for x: venue 'coinex' is retired.")


# ============================================================================ entry points fail closed
def test_run_paper_refuses_before_any_ledger_client_or_network(no_exchange, caplog):
    import run_paper
    importlib.reload(run_paper)  # picks up OF2_STATE_DIR
    made = []
    run_paper.PaperTrader = lambda *a, **k: made.append(1)
    try:
        with caplog.at_level("CRITICAL"):
            code = run_paper.main(["--pairs", "BTCUSDT", "--steps", "1", "--every", "0"])
    finally:
        importlib.reload(run_paper)
    assert code == venues.EXIT_VENUE_UNAVAILABLE == 4
    assert made == [] and not (no_exchange / "state").exists()
    text = caplog.text
    assert "VENUE UNAVAILABLE (RETIRED)" in text and "paper trading (run_paper.py)" in text and "no ledger" in text


def test_run_paper_refuses_in_a_separate_process(tmp_path):
    env = dict(os.environ, OF2_STATE_DIR=str(tmp_path / "state"), OF2_CACHE_DIR=str(tmp_path / "cache"),
               PYTHONDONTWRITEBYTECODE="1")
    code = PRELUDE + textwrap.dedent("""
        import run_paper
        raise SystemExit(run_paper.main(["--steps", "1", "--every", "0"]))
    """)
    p = subprocess.run([sys.executable, "-c", code], cwd=APP, capture_output=True, text=True, timeout=120, env=env)
    assert p.returncode == 4, p.stderr
    assert "VENUE UNAVAILABLE (RETIRED)" in p.stderr and "2026-09-29" in p.stderr
    assert not (tmp_path / "state").exists()


@pytest.mark.parametrize("module,argv", [
    ("auto_tuner", ["--pairs", "BTCUSDT"]),
    ("backtest_suite", ["--pairs", "BTCUSDT", "--oos"]),
    ("continuous_learning", ["--pairs", "BTCUSDT"]),
    ("walk_forward_backtest", ["--pairs", "BTCUSDT"]),
    ("Optuna_tune", ["--pair", "BTCUSDT", "--trials", "1"]),
])
def test_market_data_scripts_refuse_and_write_nothing(no_exchange, monkeypatch, capsys, module, argv):
    mod = SCRIPTS[module]
    monkeypatch.setattr(mod, "fetch_klines", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched")))
    if hasattr(mod, "APP_ROOT"):
        monkeypatch.setattr(mod, "APP_ROOT", str(no_exchange))
    before = _files(no_exchange)
    assert mod.main(argv) == venues.EXIT_VENUE_UNAVAILABLE
    out = capsys.readouterr().out
    assert "VENUE UNAVAILABLE (RETIRED)" in out and "market data" in out
    assert _files(no_exchange) == before


def test_historical_download_refuses_but_cached_candles_stay_readable(no_exchange):
    with pytest.raises(venues.VenueRetired):
        historical.save_historical_data("BTCUSDT", "1h", 10)
    from tests.synthetic import synthetic_ohlcv
    df = synthetic_ohlcv(50, seed=1)
    core_data.save_data(df, "BTCUSDT", "1h")  # an existing cached history (temporary cache folder)
    back = historical.load_historical_data("BTCUSDT", "1h")
    assert len(back) == 50 and back.attrs["source"] == "cache"


def test_historical_script_exits_with_the_reason(tmp_path):
    env = dict(os.environ, OF2_CACHE_DIR=str(tmp_path / "cache"), PYTHONDONTWRITEBYTECODE="1")
    code = PRELUDE + textwrap.dedent("""
        import runpy
        runpy.run_path(os.path.join(sys.path[0], "data", "historical", "historical.py"), run_name="__main__")
    """)
    p = subprocess.run([sys.executable, "-c", code], cwd=APP, capture_output=True, text=True, timeout=120, env=env)
    assert p.returncode == 4 and "VENUE UNAVAILABLE (RETIRED)" in p.stdout, p.stderr
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("call", [
    lambda dm: dm.get_top_coinex_symbols_marketcap(10),
    lambda dm: dm.update_historical_data(["BTCUSDT", "ETHUSDT"]),
    lambda dm: dm.load_data_for_backtest("BTCUSDT"),
], ids=["pair_universe", "cache_refresh", "backtest_data"])
def test_data_manager_helpers_raise_instead_of_returning_partial_results(no_exchange, call):
    with pytest.raises(venues.VenueRetired):
        call(data_manager)


def test_volatile_pair_scan_raises_instead_of_silently_returning_nothing(no_exchange):
    with pytest.raises(venues.VenueRetired):
        helpers.get_volatile_pairs()


def test_legacy_coinex_websocket_feed_is_gone():
    assert not os.path.exists(os.path.join(APP, "legacy", "ws_feed.py"))


def test_these_tests_leave_the_real_fetch_function_bound():
    """Guards the import-order pitfall: the gated modules must still hold core_data's real fetch_klines."""
    for mod in [*SCRIPTS.values(), data_manager] + [m for m in (historical, walkforward_optuna) if m]:
        assert mod.fetch_klines is core_data.fetch_klines, mod.__name__


def test_legacy_walk_forward_refuses(no_exchange):
    if walkforward_optuna is None:
        pytest.skip("optuna not installed")
    with pytest.raises(venues.VenueRetired):
        walkforward_optuna.load_klines("BTCUSDT", "1h", 100)


# ============================================================================ saved selections
def test_a_saved_venue_selection_cannot_be_stored_or_used(tmp_path):
    """The only saved-settings file (utils/user_settings.py, read here and not changed) has no venue setting: a
    stale saved 'venue: coinex' is refused when saving and ignored when loading. It is never acted on."""
    from utils import user_settings as us
    path = us.settings_path(str(tmp_path))
    with pytest.raises(Exception):
        us.save(path, {"venue": "coinex"})
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"venue": "coinex", "exchange": "coinex", "pairs": ["BTCUSDT"]}, f)
    loaded = us.load(path)
    assert "venue" not in loaded and "exchange" not in loaded and loaded.get("pairs") == ["BTCUSDT"]


# ============================================================================ inventory
# These reach market data only through core_data.get_client(), which refuses while no venue is active.
ROUTED = {"main.py", "core/paper_trader.py", "core/core_data.py", "core/coinex_client.py"}
USE = re.compile(r"\bfetch_klines\(|\bget_client\(|CoinExClient\(|top_usdt_markets\(|COINEX_WS_URL\b")


def test_every_other_coinex_data_path_is_gated():
    ungated = []
    for d, dirs, files in os.walk(APP):
        rel_dir = os.path.relpath(d, APP).replace("\\", "/")
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            if not fn.endswith(".py"):
                continue
            rel = fn if rel_dir == "." else f"{rel_dir}/{fn}"
            if rel in ROUTED:
                continue
            src = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
            if USE.search(src) and "venues.require_active(" not in src:
                ungated.append(rel)
    assert ungated == []


def test_no_app_code_can_create_the_coinex_client(no_exchange):
    makers = []
    for d, dirs, files in os.walk(APP):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            if fn.endswith(".py") and fn != "coinex_client.py":
                if "CoinExClient(" in open(os.path.join(d, fn), encoding="utf-8", errors="replace").read():
                    makers.append(fn)
    assert makers == []
    with pytest.raises(venues.VenueRetired):
        core_data.get_client()
    assert "Test CoinEx connection" not in open(os.path.join(APP, "main.py"), encoding="utf-8").read()


def test_market_data_without_a_venue_uses_saved_candles_or_refuses(tmp_path, monkeypatch):
    monkeypatch.setenv("OF2_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(requests.Session, "request",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("network used")))
    monkeypatch.setattr(core_data, "_client", None)
    with pytest.raises(venues.VenueRetired):
        core_data.fetch_klines("BTCUSDT", "1h", 10)
    with pytest.raises(cx.CandleDataError, match="missing .*Open"):              # an incomplete candle table is refused, not cached
        core_data.save_data(pd.DataFrame({"created_at": [1, 2], "Close": [10.0, 11.0]}), "BTCUSDT", "1h")
    opens = [1735689600000, 1735693200000]
    core_data.save_data(pd.DataFrame({"created_at": opens, "timestamp": pd.to_datetime(opens, unit="ms", utc=True), "Open": [10.0, 11.0],
                                      "High": [12.0, 12.0], "Low": [9.0, 10.0], "Close": [10.0, 11.0], "Volume": [1.0, 1.0]}), "BTCUSDT", "1h")
    got = core_data.fetch_klines("BTCUSDT", "1h", 10)
    assert got.attrs["source"] == "cache" and len(got) == 2
    with pytest.raises(venues.VenueRetired):
        core_data.fetch_klines("BTCUSDT", "1h", 10, use_cache_fallback=False)


def test_live_trading_is_still_locked():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
