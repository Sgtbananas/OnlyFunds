"""Synthetic tests for the offline market-context report.

Run under the network guard. Every input is a synthetic daily CSV written to a pytest temporary folder.

Expected figures are recomputed here with numpy straight from the synthetic closes, independently of the contract.
"""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(APP, "research"))
import feature_contract as FC  # noqa: E402  (the checkout's contract, read-only)
import market_context_report as M  # noqa: E402

AS_OF = "2026-11-15T00:00:00Z"
START = pd.Timestamp("2026-01-01", tz="UTC")
DECISION = pd.Timestamp("2026-11-14", tz="UTC")          # the last bar fully closed at AS_OF
N = (DECISION - START).days + 1                           # closed bars from START through DECISION (318)
FUTURE = 3                                                # bars after the decision bar written to every file
LABEL = {"ret20": "reference_log_return_20d", "ret60": "reference_log_return_60d",
         "ma200": "reference_log_distance_from_200d_average", "vol20": "reference_volatility_20d_of_daily_log_returns",
         "dd90": "reference_drawdown_from_90d_high", "breadth": "breadth_share_above_50d_average"}


def _strict(text):
    def no_constant(c):
        raise ValueError(f"non-strict JSON constant {c}")
    return json.loads(text, parse_constant=no_constant)


def curve(kind, n=N + FUTURE, scale=1.0):
    i = np.arange(n, dtype=float)
    if kind == "flat":
        c = np.full(n, 100.0)
    elif kind == "bull":
        c = 100 * np.exp(0.002 * i)
    elif kind == "bear":
        c = 100 * np.exp(-0.003 * i)
    elif kind == "recovery":                              # a long decline, then the last 25 closed days rise
        turn = N - 25
        c = np.where(i < turn, 100 * np.exp(-0.004 * i), 100 * np.exp(-0.004 * turn + 0.006 * (i - turn)))
    else:
        raise ValueError(kind)
    return c * scale


def write(folder, symbol, closes, start=START, drop=(), mutate=None):
    """A synthetic <symbol>_1d.csv: ISO UTC open times, consistent OHLCV. ``drop`` removes bars by open day."""
    closes = np.asarray(closes, float)
    t = pd.date_range(start, periods=len(closes), freq="D", tz="UTC")
    o = np.r_[closes[0], closes[:-1]]
    df = pd.DataFrame({"timestamp": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "Open": o,
                       "High": np.maximum(o, closes) * 1.001, "Low": np.minimum(o, closes) * 0.999,
                       "Close": closes, "Volume": 1000.0})
    if drop:
        df = df[~t.isin(pd.DatetimeIndex([pd.Timestamp(d, tz="UTC") for d in drop]))]
    if mutate is not None:
        df = mutate(df)
    path = os.path.join(str(folder), f"{symbol}_1d.csv")
    df.to_csv(path, index=False)
    return path


def report(folder, symbols, as_of=AS_OF, reference="BTCUSDT"):
    return M.build(str(folder), list(symbols), as_of, reference, APP)


def closed(c, through=DECISION):
    """The closes of bars opened on or before ``through`` (curve index 0 = START)."""
    return np.asarray(c, float)[: (through - START).days + 1]


def expected_reference(c):
    """The five reference figures from complete closes ending at the decision bar (numpy, independent)."""
    c = np.asarray(c, float)
    d = len(c) - 1
    lr = np.diff(np.log(c))
    return {LABEL["ret20"]: math.log(c[d] / c[d - 20]), LABEL["ret60"]: math.log(c[d] / c[d - 60]),
            LABEL["ma200"]: math.log(c[d] / np.mean(c[d - 199:d + 1])),
            LABEL["vol20"]: float(np.std(lr[-20:], ddof=1)), LABEL["dd90"]: float(c[d] / np.max(c[d - 89:d + 1]) - 1)}


def expected_breadth(series):
    """{symbol: closes ending at the decision bar, complete over the last 50 days} -> (above, eligible)."""
    eligible = sorted(series)
    above = [s for s in eligible if series[s][-1] > np.mean(series[s][-50:])]
    return above, eligible


def assert_close(got, want, tol=1e-10):
    assert set(got) >= set(want)
    for k, v in want.items():
        assert got[k] is not None, k
        # Rolling variance can leave a sub-nanounit residue for constant log returns.
        absolute_tolerance = 1e-9 if k == LABEL["vol20"] and abs(v) < 1e-12 else 1e-12
        assert math.isclose(got[k], v, rel_tol=tol, abs_tol=absolute_tolerance), (k, got[k], v)


# ----------------------------------------------------------------------------------------------- identity
def test_the_installed_report_locates_its_checkout():
    assert os.path.samefile(M.DEFAULT_APP, APP)


# ----------------------------------------------------------------------------------------------- scenarios
@pytest.mark.parametrize("kind", ["flat", "bull", "bear", "recovery"])
def test_market_scenarios_match_independent_figures(tmp_path, kind):
    alts = {"flat": ("flat", "flat", "flat"), "bull": ("bull", "bull", "bull"), "bear": ("bear", "bear", "bear"),
            "recovery": ("recovery", "bear", "recovery")}[kind]
    curves = {"BTCUSDT": curve(kind)}
    for s, k, scale in zip(("ETHUSDT", "XRPUSDT", "ADAUSDT"), alts, (0.3, 2.0, 7.0)):
        curves[s] = curve(k, scale=scale)
    for s, c in curves.items():
        write(tmp_path, s, c)
    doc = report(tmp_path, list(curves))
    assert doc["status"] == "OK" and doc["missing_symbols"] == {} and doc["stale_symbols"] == {}
    btc = closed(curves["BTCUSDT"])
    assert_close(doc["market"], expected_reference(btc))
    above, eligible = expected_breadth({s: closed(c) for s, c in curves.items()})
    b = doc["breadth"]
    assert (b["above_symbols"], b["eligible_symbols"]) == (above, eligible)
    assert (b["above"], b["eligible"]) == (len(above), len(eligible)) and b["not_eligible"] == []
    assert math.isclose(b["share"], len(above) / len(eligible)) and b["share"] == doc["market"][LABEL["breadth"]]
    m = doc["market"]
    if kind == "flat":
        assert m[LABEL["ret20"]] == 0 and m[LABEL["ma200"]] == 0 and m[LABEL["dd90"]] == 0
        assert abs(m[LABEL["vol20"]]) < 1e-15
        assert b["above"] == 0 and b["share"] == 0.0     # strict "above": a flat market has zero breadth
    elif kind == "bull":
        assert m[LABEL["ret20"]] > 0 and m[LABEL["ma200"]] > 0 and m[LABEL["dd90"]] == 0 and b["share"] == 1.0
    elif kind == "bear":
        assert m[LABEL["ret20"]] < 0 and m[LABEL["ma200"]] < 0 and m[LABEL["dd90"]] < 0 and b["share"] == 0.0
    else:                                                 # early recovery: momentum up, still below the 200d average
        assert m[LABEL["ret20"]] > 0 and m[LABEL["ma200"]] < 0 and m[LABEL["dd90"]] < 0
        assert b["above_symbols"] == ["ADAUSDT", "BTCUSDT", "ETHUSDT"] and b["eligible"] == 4 and b["share"] == 0.75
    assert doc["external_sentiment"]["status"] == "UNAVAILABLE" and doc["external_sentiment"]["value"] is None


def test_the_figures_are_the_contracts_own_on_the_closed_bars(tmp_path):
    curves = {"BTCUSDT": curve("recovery"), "ETHUSDT": curve("bull", scale=0.3)}
    for s, c in curves.items():
        write(tmp_path, s, c)
    doc = report(tmp_path, list(curves))
    defs = [d for d in FC.DEFAULT_FEATURES if d.name in M.MARKET]
    assert doc["contract"] == FC.CONTRACT_VERSION and doc["feature_set_sha256"] == FC.feature_set_sha256(defs)
    bars = {}
    for s in curves:
        raw = pd.read_csv(os.path.join(tmp_path, f"{s}_1d.csv"))
        kept = raw[pd.to_datetime(raw["timestamp"], utc=True) <= DECISION]
        bars[s] = FC.validate_bars(s, kept, "1d")
        assert doc["inputs"][s]["bars_sha256"] == bars[s].sha256
        assert doc["inputs"][s]["later_bars_ignored"] == FUTURE and doc["inputs"][s]["bars_used"] == N
    row = FC.build_features(bars, defs, "BTCUSDT").values.loc[(DECISION + pd.Timedelta(days=1), "BTCUSDT")]
    for d in defs:
        assert doc["market"][M.LABELS[d.name]] == float(row[d.name])


# ----------------------------------------------------------------------------------------------- exact UTC close
@pytest.mark.parametrize("as_of,decision", [
    ("2026-11-15T00:00:00Z", "2026-11-14"),
    ("2026-11-14T23:59:59.999999Z", "2026-11-13"),
    ("2026-11-15T10:59:59+11:00", "2026-11-13"),            # 23:59:59 UTC on 14 November
    ("2026-11-15T11:00:00+11:00", "2026-11-14"),            # exactly 00:00 UTC on 15 November
    ("2026-11-15 00:00:00", "2026-11-14"),                  # no offset: read as UTC
    ("2026-11-15T23:59:59Z", "2026-11-14"),
])
def test_the_decision_bar_is_the_last_one_fully_closed_at_as_of(tmp_path, as_of, decision):
    c = curve("bull")
    write(tmp_path, "BTCUSDT", c)
    doc = report(tmp_path, ["BTCUSDT"], as_of=as_of)
    d = pd.Timestamp(decision, tz="UTC")
    assert doc["decision_bar_open_utc"] == d.isoformat()
    assert doc["decision_time_utc"] == (d + pd.Timedelta(days=1)).isoformat()
    assert pd.Timestamp(doc["decision_time_utc"]) <= pd.Timestamp(doc["as_of_utc"])
    assert doc["inputs"]["BTCUSDT"]["last_open"] == d.isoformat()
    assert doc["inputs"]["BTCUSDT"]["later_bars_ignored"] == N + FUTURE - ((d - START).days + 1)
    assert_close(doc["market"], expected_reference(closed(c, d)))


# ----------------------------------------------------------------------------------------------- future bars
def test_changing_or_corrupting_unclosed_bars_leaves_the_report_byte_identical(tmp_path):
    curves = {"BTCUSDT": curve("recovery"), "ETHUSDT": curve("bull", scale=0.3), "XRPUSDT": curve("bear", scale=2)}
    for s, c in curves.items():
        write(tmp_path, s, c)
    before = json.dumps(report(tmp_path, list(curves)), sort_keys=True, allow_nan=False)

    def corrupt(df):                                     # every bar after the decision bar becomes absurd or invalid
        df = df.copy()
        late = pd.to_datetime(df["timestamp"], utc=True) > DECISION
        df.loc[late, "Close"] = df.loc[late, "Close"] * 50
        df.loc[late, "High"] = -1.0                      # would be refused (INVALID_BAR) if it were ever validated
        df.loc[late, "Volume"] = -5.0
        return df
    for s, c in curves.items():
        write(tmp_path, s, c, mutate=corrupt)
    assert json.dumps(report(tmp_path, list(curves)), sort_keys=True, allow_nan=False) == before


def test_more_unclosed_bars_change_only_the_ignored_count(tmp_path):
    curves = {"BTCUSDT": curve("bull"), "ETHUSDT": curve("bear", scale=0.3)}
    for s, c in curves.items():
        write(tmp_path, s, c)
    a = report(tmp_path, list(curves))
    for s in curves:
        write(tmp_path, s, curve("bull" if s == "BTCUSDT" else "bear", n=N + 40, scale=1.0 if s == "BTCUSDT" else 0.3))
    b = report(tmp_path, list(curves))
    for s in curves:
        assert (a["inputs"][s]["later_bars_ignored"], b["inputs"][s]["later_bars_ignored"]) == (FUTURE, 40)
        a["inputs"][s].pop("later_bars_ignored"), b["inputs"][s].pop("later_bars_ignored")
    assert a == b


# ----------------------------------------------------------------------------------------------- missing and stale
def test_a_missing_reference_gives_no_figures(tmp_path):
    write(tmp_path, "ETHUSDT", curve("bull"))
    doc = report(tmp_path, ["BTCUSDT", "ETHUSDT"])
    assert doc["status"] == "REFERENCE_MISSING" and doc["missing_symbols"] == {"BTCUSDT": "no file"}
    assert all(v is None for v in doc["market"].values()) and set(doc["market"]) == set(LABEL.values())
    assert (doc["breadth"]["above"], doc["breadth"]["eligible"], doc["breadth"]["share"]) == (None, None, None)
    assert "feature_set_sha256" not in doc and "ETHUSDT" in doc["inputs"]


@pytest.mark.parametrize("case,reason", [
    ("only_future_bars", "no bar on or before the decision day"),
    ("duplicate_bar", "refused by the contract: DUPLICATE_BAR"),
    ("bad_timestamp", "unparseable timestamps"),
    ("no_timestamp", "no timestamp column"),
])
def test_an_unusable_reference_file_is_missing_not_guessed(tmp_path, case, reason):
    write(tmp_path, "ETHUSDT", curve("bull"))
    if case == "only_future_bars":
        write(tmp_path, "BTCUSDT", curve("bull", n=5), start=DECISION + pd.Timedelta(days=1))
    else:
        def mutate(df):
            if case == "duplicate_bar":
                return pd.concat([df, df.iloc[[100]]], ignore_index=True)
            if case == "bad_timestamp":
                df = df.copy()
                df.loc[df.index[5], "timestamp"] = "not a time"
                return df
            return df.rename(columns={"timestamp": "time"})
        write(tmp_path, "BTCUSDT", curve("bull"), mutate=mutate)
    doc = report(tmp_path, ["BTCUSDT", "ETHUSDT"])
    assert doc["status"] == "REFERENCE_MISSING" and doc["missing_symbols"]["BTCUSDT"] == reason
    assert all(v is None for v in doc["market"].values())


@pytest.mark.parametrize("drop,behind", [(("2026-11-13", "2026-11-14"), 2), (("2026-11-14",), 1)])
def test_a_stale_reference_gives_no_figures(tmp_path, drop, behind):
    """The reference has no bar on the decision day (here with later bars present too): no figure is computed."""
    write(tmp_path, "ETHUSDT", curve("bull"))
    write(tmp_path, "BTCUSDT", curve("bull"), drop=drop)
    doc = report(tmp_path, ["BTCUSDT", "ETHUSDT"])
    assert doc["status"] == "REFERENCE_STALE"
    assert doc["stale_symbols"]["BTCUSDT"]["days_behind"] == behind
    assert all(v is None for v in doc["market"].values()) and doc["breadth"]["share"] is None
    assert "feature_set_sha256" not in doc


def test_a_stale_alt_is_reported_and_left_out_of_breadth(tmp_path):
    curves = {"BTCUSDT": curve("bull"), "ETHUSDT": curve("bull", scale=0.3), "XRPUSDT": curve("bear", scale=2)}
    for s, c in curves.items():
        write(tmp_path, s, c, drop=(("2026-11-11", "2026-11-12", "2026-11-13", "2026-11-14")
                                    if s == "ETHUSDT" else ()))
    doc = report(tmp_path, list(curves))
    assert doc["status"] == "OK" and doc["stale_symbols"] == {"ETHUSDT": {"last_open": "2026-11-10T00:00:00+00:00",
                                                                          "days_behind": 4}}
    b = doc["breadth"]
    assert b["eligible_symbols"] == ["BTCUSDT", "XRPUSDT"] and b["above_symbols"] == ["BTCUSDT"]
    assert b["share"] == 0.5 and b["not_eligible"] == ["ETHUSDT"]
    assert_close(doc["market"], expected_reference(closed(curves["BTCUSDT"])))


def test_an_interior_reference_gap_removes_only_the_windows_that_cover_it(tmp_path):
    c = curve("bull")
    write(tmp_path, "BTCUSDT", c, drop=("2026-11-04",))          # 10 days before the decision bar
    doc = report(tmp_path, ["BTCUSDT"])
    assert doc["status"] == "OK" and doc["inputs"]["BTCUSDT"]["missing_bars_inside"] == 1
    want = expected_reference(closed(c))
    m = doc["market"]
    assert math.isclose(m[LABEL["ret20"]], want[LABEL["ret20"]], rel_tol=1e-10)       # endpoints only
    assert math.isclose(m[LABEL["ret60"]], want[LABEL["ret60"]], rel_tol=1e-10)
    assert m[LABEL["vol20"]] is None and m[LABEL["ma200"]] is None and m[LABEL["dd90"]] is None
    assert m[LABEL["breadth"]] is None and doc["breadth"]["eligible"] == 0 and doc["breadth"]["share"] is None


# ----------------------------------------------------------------------------------------------- partial breadth
def test_partial_breadth_coverage_counts_only_eligible_symbols(tmp_path):
    curves = {"BTCUSDT": curve("bull"), "ETHUSDT": curve("bull", scale=0.3), "XRPUSDT": curve("bear", scale=2)}
    for s, c in curves.items():
        write(tmp_path, s, c)
    write(tmp_path, "ADAUSDT", curve("bull", n=48), start=DECISION - pd.Timedelta(days=44))   # 45 closed bars
    write(tmp_path, "SOLUSDT", curve("bull"), drop=("2026-11-01",))                         # a gap inside 50 days
    symbols = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "ADAUSDT", "SOLUSDT", "DOGEUSDT"]             # DOGE has no file
    doc = report(tmp_path, symbols)
    b = doc["breadth"]
    assert doc["status"] == "OK" and doc["missing_symbols"] == {"DOGEUSDT": "no file"}
    assert b["eligible_symbols"] == ["BTCUSDT", "ETHUSDT", "XRPUSDT"] and b["above_symbols"] == ["BTCUSDT", "ETHUSDT"]
    assert (b["above"], b["eligible"]) == (2, 3) and math.isclose(b["share"], 2 / 3)
    assert b["share"] == doc["market"][LABEL["breadth"]]
    assert b["not_eligible"] == ["ADAUSDT", "DOGEUSDT", "SOLUSDT"] and b["window_days"] == 50
    assert doc["inputs"]["ADAUSDT"]["bars_used"] == 45 and doc["inputs"]["SOLUSDT"]["missing_bars_inside"] == 1


def test_one_usable_symbol_is_reported_as_one_of_one(tmp_path):
    write(tmp_path, "BTCUSDT", curve("bull"))
    write(tmp_path, "ETHUSDT", curve("bull", n=30), start=DECISION - pd.Timedelta(days=26))
    doc = report(tmp_path, ["BTCUSDT", "ETHUSDT"])
    b = doc["breadth"]
    assert (b["above"], b["eligible"], b["share"]) == (1, 1, 1.0) and b["not_eligible"] == ["ETHUSDT"]


# ----------------------------------------------------------------------------------------------- input refusals
BAD_TOKENS = ["../ETHUSDT", "..\\ETHUSDT", "ETH/USDT", "eth", "ETH.USDT", "C:ETH", "ETHUSDT ", "ETHUSDT:x", "A", "",
              "\u00c9THUSDT", "ETHUSDT\x00", None]


@pytest.mark.parametrize("bad", BAD_TOKENS)
@pytest.mark.parametrize("where", ["symbol", "reference"])
def test_a_malformed_pair_is_refused_before_any_file_lookup(tmp_path, monkeypatch, bad, where):
    write(tmp_path, "BTCUSDT", curve("bull"))

    def boom(*a, **k):
        raise AssertionError("a file was looked up for a malformed token")
    monkeypatch.setattr(M, "_bars_file", boom)
    monkeypatch.setattr(M.pd, "read_csv", boom)
    symbols, ref = (["BTCUSDT", bad], "BTCUSDT") if where == "symbol" else (["BTCUSDT"], bad)
    with pytest.raises(M.Refused) as e:
        M.build(str(tmp_path), symbols, AS_OF, ref, APP)
    assert "not a plain pair name" in str(e.value)


def test_other_argument_refusals(tmp_path):
    write(tmp_path, "BTCUSDT", curve("bull"))
    for args, text in [((str(tmp_path), ["BTCUSDT"], AS_OF, "ETHUSDT", APP), "must be one of the --symbol values"),
                       ((str(tmp_path), ["BTCUSDT"], AS_OF, "BTCUSDT", None), "--app-dir is required"),
                       ((str(tmp_path), ["BTCUSDT"], AS_OF, "BTCUSDT", str(tmp_path)), "feature_contract.py not found"),
                       ((str(tmp_path / "nope"), ["BTCUSDT"], AS_OF, "BTCUSDT", APP), "is not a folder"),
                       ((str(tmp_path), ["BTCUSDT"], "not a time", "BTCUSDT", APP), "is not a time")]:
        with pytest.raises(M.Refused) as e:
            M.build(*args)
        assert text in str(e.value), (args, str(e.value))


def _outside(tmp_path):
    inside, outside = tmp_path / "bars", tmp_path / "elsewhere"
    inside.mkdir()
    outside.mkdir()
    write(inside, "BTCUSDT", curve("bull"))
    target = write(outside, "ETHUSDT", curve("bear"))
    return inside, outside, target


def test_a_real_link_to_a_file_outside_the_folder_is_refused(tmp_path):
    inside, _, target = _outside(tmp_path)
    try:
        os.symlink(target, inside / "ETHUSDT_1d.csv")
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"this Windows account cannot create symbolic links ({e.__class__.__name__}); "
                    "the mocked-resolution tests cover the same path")
    with pytest.raises(M.Refused) as e:
        report(inside, ["BTCUSDT", "ETHUSDT"])
    assert "does not resolve to a file inside --bars-dir" in str(e.value)


@pytest.mark.parametrize("redirect", ["outside_folder", "same_folder_other_name", "outside_reference"])
def test_a_file_resolving_outside_the_folder_is_refused_with_mocked_resolution(tmp_path, monkeypatch, redirect):
    """Windows may refuse to create a link, so the link's resolution is simulated: the file exists in the folder
    (``lexists``), but ``realpath`` reports where a link would lead. The candidate must refuse, not read it."""
    inside, outside, target = _outside(tmp_path)
    write(inside, "ETHUSDT", curve("bull"))                          # the placeholder that "is" the link
    sym = "BTCUSDT" if redirect == "outside_reference" else "ETHUSDT"
    link = os.path.join(os.path.realpath(str(inside)), f"{sym}_1d.csv")
    lead = target if redirect != "same_folder_other_name" else os.path.join(os.path.realpath(str(inside)),
                                                                            "XRPUSDT_1d.csv")
    real = os.path.realpath
    monkeypatch.setattr(M.os.path, "realpath",
                        lambda p, *a, **k: lead if os.path.normcase(os.path.abspath(p)) == os.path.normcase(link)
                        else real(p, *a, **k))
    read = []
    monkeypatch.setattr(M.pd, "read_csv", lambda p, *a, **k: read.append(p) or pd.DataFrame())
    with pytest.raises(M.Refused) as e:
        report(inside, ["BTCUSDT", "ETHUSDT"])
    assert "does not resolve to a file inside --bars-dir" in str(e.value)
    assert not any(os.path.normcase(str(p)) == os.path.normcase(lead) for p in read), "the redirected file was read"


def test_the_main_entry_prints_a_refusal_with_exit_2(tmp_path, capsys):
    code = M.main(["--bars-dir", str(tmp_path), "--symbol", "BTCUSDT", "--symbol", "../X", "--as-of", AS_OF,
                   "--app-dir", APP])
    out = _strict(capsys.readouterr().out)
    assert code == 2 and out["status"] == "REFUSED" and "not a plain pair name" in out["reason"]


# ----------------------------------------------------------------------------------------------- command line
def _cli(*args):
    return subprocess.run([sys.executable, "-B", "-m", "research.market_context_report", *args],
                          capture_output=True, text=True, cwd=APP,
                          env=dict(os.environ), timeout=300)


def test_the_command_line_prints_deterministic_strict_json_equal_to_the_library(tmp_path):
    curves = {"BTCUSDT": curve("recovery"), "ETHUSDT": curve("bull", scale=0.3), "XRPUSDT": curve("bear", scale=2)}
    for s, c in curves.items():
        write(tmp_path, s, c)
    args = ["--bars-dir", str(tmp_path), "--as-of", AS_OF]
    for s in curves:
        args += ["--symbol", s]
    first, second = _cli(*args), _cli(*args)
    assert first.returncode == 0 and second.returncode == 0, first.stderr[-2000:]
    assert first.stdout == second.stdout and first.stderr == second.stderr
    doc = _strict(first.stdout)
    lib = report(tmp_path, list(curves))
    assert doc == json.loads(json.dumps(lib))
    assert first.stdout == json.dumps(lib, indent=1, sort_keys=True, allow_nan=False) + "\n"
    assert doc["status"] == "OK" and doc["decision_bar_open_utc"] == DECISION.isoformat()


def test_the_command_line_reports_nulls_strictly_and_refuses_with_exit_2(tmp_path):
    write(tmp_path, "ETHUSDT", curve("bull"))
    out = _cli("--bars-dir", str(tmp_path), "--symbol", "BTCUSDT", "--symbol", "ETHUSDT", "--as-of", AS_OF,
               "--app-dir", APP)
    assert out.returncode == 0 and "NaN" not in out.stdout and "Infinity" not in out.stdout
    doc = _strict(out.stdout)
    assert doc["status"] == "REFERENCE_MISSING" and all(v is None for v in doc["market"].values())
    bad = _cli("--bars-dir", str(tmp_path), "--symbol", "BTCUSDT", "--symbol", "eth", "--as-of", AS_OF,
               "--app-dir", APP)
    ref = _strict(bad.stdout)
    assert bad.returncode == 2 and ref["status"] == "REFUSED" and set(ref) == {"report", "status", "reason"}
    nodir = _cli("--bars-dir", str(tmp_path), "--symbol", "BTCUSDT", "--as-of", AS_OF,
                 "--app-dir", str(tmp_path))
    assert nodir.returncode == 2 and "feature_contract.py not found" in _strict(nodir.stdout)["reason"]
