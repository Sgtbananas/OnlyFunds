"""research.benchmark_shortlist: a fixed shortlist judged against holding USDT first, then against holding BTC."""
import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research"))
import benchmark_shortlist as BS  # noqa: E402

DEV_DAYS, VAL_DAYS = len(BS.window_days(BS.WINDOWS["DEV"])), len(BS.window_days(BS.WINDOWS["VAL"]))


def write_btc(data_dir, daily=0.002, drop_day=None):
    os.makedirs(data_dir, exist_ok=True)
    lines, price = [BS.CSV_HEADER], 100.0
    for d in pd.date_range("2019-01-01", "2024-12-31", freq="D"):
        if drop_day and str(d.date()) == drop_day:
            continue
        o, price = price, price * (1 + daily)
        lines.append(f"{d.strftime('%Y-%m-%dT00:00:00Z')},0,{o},{max(o, price) + 1},{min(o, price) - 1},{price},1,1,1")
    with open(os.path.join(data_dir, "BTCUSDT_1d.csv"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def write_trial(research, tid, dev=0.0005, val=0.0005, exposure=5.0, holdout=10.0, dev_len=DEV_DAYS):
    os.makedirs(os.path.join(research, "trials"), exist_ok=True)
    data = {"spec": {"family": "momentum", "params": {}}, "main": {"avg_exposure_pct": exposure},
            "holdout": {"return_pct": holdout} if holdout is not None else None,
            "returns": {"dev": [dev] * dev_len, "val": [val] * VAL_DAYS}}
    with open(os.path.join(research, "trials", f"{tid}.json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh)


def write_cycle(research, table):
    os.makedirs(os.path.join(research, "reports"), exist_ok=True)
    with open(os.path.join(research, "reports", "cycle_2026-12-07.json"), "w", encoding="utf-8") as fh:
        json.dump({"table": table}, fh)


def row(tid, fam, dsr, sharpe=1.0):
    return {"trial_id": tid, "family": fam, "dsr": dsr, "dev_sharpe_annual": sharpe}


def test_pick_shortlist_best_per_family_dev_only():
    table = [row("A", "momentum", 0.2), row("B", "momentum", 0.3), row("C", "breakout", 0.1),
             row("D", "gbm", 0.5, sharpe=-0.1), row("E", "range", None), row("F", "rs", 0.25)]
    assert [p["trial_id"] for p in BS.pick_shortlist(table, 2)] == ["B", "F"]
    assert [p["trial_id"] for p in BS.pick_shortlist(table, 9)] == ["B", "F", "C"]


@pytest.mark.parametrize("table, message", [([row("D", "gbm", 0.5, sharpe=-1)], "no trial"),
                                            ([{"family": "x"}], "lacks")])
def test_pick_shortlist_refuses(table, message):
    with pytest.raises(BS.BenchmarkError, match=message):
        BS.pick_shortlist(table)


def test_run_ladder_usdt_first_then_btc(tmp_path):
    research, data, state = str(tmp_path / "r"), str(tmp_path / "d"), str(tmp_path / "s")
    write_btc(data, daily=0.002)
    write_trial(research, "WIN", dev=0.0005, val=0.0005)           # beats USDT; far behind BTC
    write_trial(research, "LOSE", dev=-0.0001, val=0.0005)         # loses USDT in DEV
    write_cycle(research, [row("WIN", "momentum", 0.3), row("LOSE", "breakout", 0.2)])
    doc = BS.run(state, research, data)
    win, lose = doc["results"]
    assert (win["trial_id"], win["beats_usdt"], win["beats_btc_risk_adjusted"]) == ("WIN", True, False)
    assert lose["beats_usdt"] is False and lose["verdict"].startswith("fails step 1")
    assert (doc["passed_usdt"], doc["passed_both"], doc["shortlist_picked_now"]) == (1, 0, True)
    assert win["windows"]["VAL"]["usdt"]["roi_pct"] == 0.0
    assert os.path.exists(os.path.join(state, "SHORTLIST_LATEST.md"))
    # pinned: a later cycle with a new leader does not change the shortlist
    write_cycle(research, [row("LOSE", "breakout", 0.9)])
    again = BS.run(state, research, data)
    assert [r["trial_id"] for r in again["results"]] == ["WIN", "LOSE"] and again["shortlist_picked_now"] is False


def test_usdt_yield_raises_the_bar(tmp_path):
    research, data, state = str(tmp_path / "r"), str(tmp_path / "d"), str(tmp_path / "s")
    write_btc(data)
    write_trial(research, "T", dev=0.00005, val=0.00005, holdout=5.0)   # about 1.8% a year
    write_cycle(research, [row("T", "momentum", 0.3)])
    assert BS.run(state, research, data, usdt_apy=0.0)["passed_usdt"] == 1
    assert BS.run(state, research, data, usdt_apy=0.05)["passed_usdt"] == 0


def test_beats_btc_when_btc_falls(tmp_path):
    research, data, state = str(tmp_path / "r"), str(tmp_path / "d"), str(tmp_path / "s")
    write_btc(data, daily=-0.0005)
    write_trial(research, "T")
    write_cycle(research, [row("T", "momentum", 0.3)])
    r, = BS.run(state, research, data)["results"]
    assert r["beats_btc_same_exposure"] is True
    assert r["beats_btc_risk_adjusted"] is False      # a constant return has no spread: Sharpe undefined, not a pass


@pytest.mark.parametrize("kwargs, message", [({"dev_len": 10}, "daily returns"), ({"exposure": 150}, "outside"),
                                             ({"dev": float("nan")}, "non-finite")])
def test_malformed_trial_raises(tmp_path, kwargs, message):
    write_trial(str(tmp_path), "T", **kwargs)
    with pytest.raises(BS.BenchmarkError, match=message) as err:
        BS.load_trial(str(tmp_path), "T")
    assert "T.json" in str(err.value)


def test_missing_inputs_raise(tmp_path):
    with pytest.raises(BS.BenchmarkError, match="no cycle_"):
        BS.run(str(tmp_path / "s"), str(tmp_path / "r"), str(tmp_path / "d"))
    with pytest.raises(BS.BenchmarkError, match="BTCUSDT_1d.csv"):
        BS.btc_returns(str(tmp_path))
    with pytest.raises(BS.BenchmarkError, match="T.json"):
        BS.load_trial(str(tmp_path), "T")
    write_btc(str(tmp_path / "d"), drop_day="2023-06-01")
    with pytest.raises(BS.BenchmarkError, match="VAL day"):
        BS.btc_returns(str(tmp_path / "d"))
    with pytest.raises(BS.BenchmarkError, match="usdt_apy"):
        BS.run(str(tmp_path / "s"), str(tmp_path / "r"), str(tmp_path / "d"), usdt_apy=5)


def test_cli_reports_errors_and_exits_1(tmp_path, capsys):
    assert BS.main(["--state", str(tmp_path / "s"), "--research-state", str(tmp_path), "--data-dir", str(tmp_path)]) == 1
    assert "ERROR: benchmark_shortlist.shortlist" in capsys.readouterr().err


def test_windows_and_format_match_the_exploration():
    import auto_explore as AE
    assert BS.WINDOWS == {"DEV": AE.DEV, "VAL": AE.VAL} and BS.CSV_HEADER == AE.CSV_HEADER


def test_malformed_btc_bar_raises(tmp_path):
    write_btc(str(tmp_path))
    with open(os.path.join(tmp_path, "BTCUSDT_1d.csv"), "a", encoding="utf-8") as fh:
        fh.write("2025-01-01T00:00:00Z,0,1,1,1,-5,1,1,1\n")
    with pytest.raises(BS.BenchmarkError, match="non-positive"):
        BS.btc_returns(str(tmp_path))
