"""Point-in-time universe builder (research/build_universe.py): made-up fixture files only, offline."""
import ast
import importlib.util
import json
import os

import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location("build_universe_under_test",
                                               os.path.join(ROOT, "research", "build_universe.py"))
BU = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BU)


def write(folder, symbol, volume, start="2019-01-01", end="2025-02-15", poison=False):
    """Flat prices; ``volume(day)`` gives the day's quote volume. ``poison`` writes garbage from 2025 on."""
    os.makedirs(folder, exist_ok=True)
    lines = [BU.CSV_HEADER]
    for d in pd.date_range(start, end, freq="D", tz="UTC"):
        if poison and d.year >= 2025:
            lines.append(f"{d:%Y-%m-%d}T00:00:00Z,x,POISON,POISON,POISON,POISON,POISON,POISON,POISON")
            continue
        lines.append(f"{d:%Y-%m-%d}T00:00:00Z,{int(d.timestamp() * 1000)},100.0,101.0,99.0,100.0,10.0,"
                     f"{float(volume(d))!r},50")
    with open(os.path.join(folder, f"{symbol}_1d.csv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def base_panel(folder, e_boost=True, poison=False):
    for i, s in enumerate(["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"]):
        write(folder, s, lambda d, i=i: 1000.0 * (5 - i), poison=poison)
    jump = pd.Timestamp("2022-01-01", tz="UTC")                 # EEE is the smallest until 2022, then the biggest
    write(folder, "EEEUSDT", (lambda d: 9000.0 if d >= jump else 100.0) if e_boost else (lambda d: 100.0),
          poison=poison)
    return folder


def test_members_are_the_top_n_by_trailing_median_quote_volume(tmp_path):
    u = BU.build(base_panel(str(tmp_path)), top=3)
    assert u["ranking"]["2019-04-01"] == ["AAAUSDT", "BBBUSDT", "CCCUSDT"]
    assert list(u["ranking"])[0] == "2019-04-01" and list(u["ranking"])[-1] == "2024-10-01" and len(u["ranking"]) == 23
    assert all(len(v) == 3 for v in u["ranking"].values())
    assert u["membership"]["AAAUSDT"] == [["2019-04-01", "2025-01-01"]]          # contiguous quarters are merged
    assert "DDDUSDT" not in u["membership"] and u["candidates_ranked"] == 5


def test_a_ranking_uses_only_bars_before_its_quarter(tmp_path):
    boosted = BU.build(base_panel(str(tmp_path / "a")), top=3)
    plain = BU.build(base_panel(str(tmp_path / "b"), e_boost=False), top=3)
    for q in boosted["ranking"]:
        if q <= "2022-01-01":                                   # the jump on 2022-01-01 is not yet in any window
            assert boosted["ranking"][q] == plain["ranking"][q], q
    assert "EEEUSDT" not in boosted["ranking"]["2022-01-01"]
    assert boosted["ranking"]["2022-04-01"][0] == "EEEUSDT"     # first quarter whose window saw the new volume
    assert boosted["membership"]["EEEUSDT"] == [["2022-04-01", "2025-01-01"]]
    assert boosted["membership"]["CCCUSDT"] == [["2019-04-01", "2022-04-01"]]   # pushed out when EEE arrived


def test_a_delisted_coin_stops_ranking_and_a_new_listing_waits_for_history(tmp_path):
    folder = base_panel(str(tmp_path))
    write(folder, "GONEUSDT", lambda d: 50000.0, end="2021-06-15")
    write(folder, "NEWUSDT", lambda d: 40000.0, start="2020-03-01")
    u = BU.build(folder, top=3)
    assert u["membership"]["GONEUSDT"] == [["2019-04-01", "2021-07-01"]]        # no bar on 2021-06-30
    assert "NEWUSDT" not in u["ranking"]["2020-04-01"]          # 31 bars in the window: fewer than 60
    assert u["membership"]["NEWUSDT"][0][0] == "2020-07-01"


def test_excluded_categories_and_short_histories_are_left_out_with_a_reason(tmp_path):
    folder = base_panel(str(tmp_path))
    for s in ("USDCUSDT", "BTCUPUSDT", "ETHBEARUSDT", "WBTCUSDT", "PAXGUSDT", "JUPUSDT"):
        write(folder, s, lambda d: 1e9)
    write(folder, "TINYUSDT", lambda d: 1e9, start="2024-08-01")
    u = BU.build(folder, top=3)
    assert u["excluded"]["USDCUSDT"] == "stablecoin or fiat" and u["excluded"]["BTCUPUSDT"] == "leveraged token"
    assert u["excluded"]["ETHBEARUSDT"] == "leveraged token"
    assert u["excluded"]["WBTCUSDT"] == u["excluded"]["PAXGUSDT"] == "wrapped, staked or commodity-backed"
    assert "fewer than 250" in u["excluded"]["TINYUSDT"]
    assert "JUPUSDT" in u["membership"] and "JUPUSDT" not in u["excluded"]      # ends in UP but is not leveraged
    assert not set(u["excluded"]) & set(u["membership"])


def test_bars_after_2024_are_never_read(tmp_path):
    clean = BU.build(base_panel(str(tmp_path / "a")), top=3)
    poisoned = BU.build(base_panel(str(tmp_path / "b"), poison=True), top=3)
    assert clean == poisoned and clean["rule"]["last_bar"] == "2024-12-31"
    qv, _ = BU.read_quote_volume(os.path.join(str(tmp_path / "b"), "AAAUSDT_1d.csv"))
    assert str(qv.index[-1].date()) == "2024-12-31"


def test_the_two_halves_are_fixed_disjoint_and_cover_every_member(tmp_path):
    folder = base_panel(str(tmp_path))
    for i in range(12):
        write(folder, f"X{i:02d}USDT", lambda d, i=i: 2000.0 + 10 * i)
    u, again = BU.build(folder, top=10), BU.build(folder, top=10)
    assert u == again
    assert set(u["main"]).isdisjoint(u["holdout"]) and set(u["main"]) | set(u["holdout"]) == set(u["membership"])
    assert u["main"] == sorted(u["main"]) and u["holdout"] == sorted(u["holdout"]) and u["main"] and u["holdout"]
    assert set(u["inputs_sha256"]) == set(u["membership"])


def test_the_output_is_written_once_and_never_replaced(tmp_path):
    folder, out = base_panel(str(tmp_path / "d")), str(tmp_path / "out" / "UNIVERSE.json")
    assert BU.main(["--data-dir", folder, "--out", out, "--top", "3"]) == 0
    first = open(out, "rb").read()
    assert BU.main(["--data-dir", folder, "--out", out, "--top", "3"]) == 0 and open(out, "rb").read() == first
    assert BU.main(["--data-dir", folder, "--out", out, "--top", "2"]) == 15 and open(out, "rb").read() == first
    assert json.loads(first)["schema"] == "of2.point_in_time_universe.v1"
    with pytest.raises(BU.UniverseError):
        BU.build(folder, top=1)


def test_the_builder_imports_only_the_standard_library_and_pandas():
    src = open(os.path.join(ROOT, "research", "build_universe.py"), encoding="utf-8").read()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    assert mods == {"argparse", "hashlib", "json", "os", "re", "sys", "pandas"}
    for word in ("requests", "urllib", "socket", "ccxt", "api_key", "secret"):
        assert word not in src, word
