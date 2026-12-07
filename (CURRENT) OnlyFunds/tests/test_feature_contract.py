"""I2 shared feature and label contract: bars, causal versioned features, separate labels, availability, folds.

Offline and synthetic only. ``research/ml_lab.py`` is imported read-only, to reproduce its missing-bar label gap
and to check that the contract's features match its definitions when no bar is missing.
"""
import ast
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))
import feature_contract as FC  # noqa: E402
import ml_lab as L  # noqa: E402

DAY = pd.Timedelta(days=1)


def utc(s):
    return pd.Timestamp(s, tz="UTC")


def walk(seed, n=420, start="2023-01-01", drop=(), freq="D"):
    """Seeded random-walk OHLCV bars (ISO timestamps); ``drop`` removes bars by open time."""
    r = np.random.default_rng(seed)
    t = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    c = 100 * np.exp(np.cumsum(r.normal(0, 0.02, n)))
    o = np.r_[100.0, c[:-1]] * np.exp(r.normal(0, 0.003, n))
    h = np.maximum(o, c) * (1 + np.abs(r.normal(0, 0.01, n)))
    lo = np.minimum(o, c) * (1 - np.abs(r.normal(0, 0.01, n)))
    df = pd.DataFrame({"timestamp": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "Open": o, "High": h, "Low": lo, "Close": c,
                       "Volume": r.uniform(1e3, 2e3, n)})
    keep = ~t.isin(pd.DatetimeIndex([utc(d) for d in drop]))
    return df[keep].reset_index(drop=True)


def counting(n=60, start="2024-01-01", drop=()):
    """Bars whose open is 100 + calendar day number, so a label value shows exactly which bars it used."""
    t = pd.date_range(start, periods=n, freq="D", tz="UTC")
    o = 100.0 + np.arange(n)
    df = pd.DataFrame({"timestamp": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "Open": o, "High": o + 1.5, "Low": o - 1.0,
                       "Close": o + 0.5, "Volume": 1000.0})
    return df[~t.isin(pd.DatetimeIndex([utc(d) for d in drop]))].reset_index(drop=True)


def bars(raw, interval="1d"):
    return {s: FC.validate_bars(s, df, interval) for s, df in raw.items()}


def label_row(lf, bar_open, symbol="X"):
    return lf.values.loc[(utc(bar_open) + DAY, symbol)]


DERIVED = FC.LabelSpec(require_complete_window=False)


# ------------------------------------------------------------------------- the reproduced missing-bar label gap
def test_ml_lab_label_gap_is_reproduced_and_the_contract_rejects_the_window():
    df = counting(drop=["2024-01-05"])
    # ml_lab shifts by row position but states the label end in calendar days
    ml = L.labels(df).iloc[0]
    assert ml.name == utc("2024-01-01")
    assert ml.label_end == utc("2024-01-22")                         # stated
    assert ml.fwd_ret == pytest.approx(np.log(122 / 101))             # used the 23 January open

    lf = FC.build_labels(bars({"X": df}))                             # default: complete window required
    row = label_row(lf, "2024-01-01")
    assert row.status == FC.MISSING_BAR
    assert np.isnan(row.fwd_ret) and np.isnan(row.y_up) and np.isnan(row.y_stress)
    assert pd.isna(row.label_end) and pd.isna(row.label_last_input)
    assert row.horizon == 20 and row.exit_open - row.entry_open == 20 * DAY
    # every decision whose window holds 5 January is rejected; the next one is complete
    v = lf.values
    assert list(v.loc[v.status == FC.MISSING_BAR, "bar_open"]) == list(pd.date_range("2024-01-01", "2024-01-04",
                                                                                      tz="UTC"))
    assert label_row(lf, "2024-01-06").status == FC.OK
    for target in FC.LABEL_COLUMNS:
        assert not FC.train_eligible(lf, target, "2030-01-01", 5).loc[(utc("2024-01-02"), "X")]


def test_derived_mode_uses_the_calendar_exit_and_the_bars_it_actually_consumed():
    lf = FC.build_labels(bars({"X": counting(drop=["2024-01-05"])}), DERIVED)
    row = label_row(lf, "2024-01-01")
    assert row.fwd_ret == pytest.approx(np.log(121 / 101))            # entry 2 January, exit 22 January opens
    assert row.y_up == 1.0
    assert np.isnan(row.y_stress) and row.status == FC.PATH_INCOMPLETE  # the low path needs 5 January
    assert row.entry_open == utc("2024-01-02") and row.exit_open == utc("2024-01-22") and row.horizon == 20
    assert row.label_last_input == utc("2024-01-22") and row.label_end == utc("2024-01-22")


def test_a_missing_exit_bar_is_never_replaced_by_the_next_available_bar():
    df = counting(drop=["2024-01-05", "2024-01-22"])
    lf = FC.build_labels(bars({"X": df}), DERIVED)
    row = label_row(lf, "2024-01-01")
    assert row.status == FC.ENDPOINT_MISSING and np.isnan(row.fwd_ret) and np.isnan(row.y_up)
    assert not FC.train_eligible(lf, "fwd_ret", "2030-01-01", 5).loc[(utc("2024-01-02"), "X")]
    # a decision whose exit falls on the missing bar keeps its horizon too
    row2 = label_row(lf, "2024-01-06")                                 # exit 27 January, present
    assert row2.exit_open == utc("2024-01-27") and row2.fwd_ret == pytest.approx(np.log(126 / 106))
    # with only the exit missing, the complete low path still gives no label: every label needs its endpoints
    only_exit = FC.build_labels(bars({"X": counting(drop=["2024-01-22"])}), DERIVED)
    row4 = label_row(only_exit, "2024-01-01")
    assert row4.status == FC.ENDPOINT_MISSING and row4[list(FC.LABEL_COLUMNS)].isna().all()
    assert pd.isna(row4.label_end) and pd.isna(row4.label_last_input)


def test_train_eligibility_requires_the_true_label_end_before_the_embargo():
    df = counting(drop=["2024-01-05"])
    lf = FC.build_labels(bars({"X": df}), DERIVED)
    key1, key2 = (utc("2024-01-02"), "X"), (utc("2024-01-03"), "X")   # decisions on the 1 and 2 January bars
    # boundary: label end 22 January must be strictly before test_start - embargo
    assert FC.train_eligible(lf, "fwd_ret", "2024-01-28", 5).loc[key1]     # cut 23 January
    assert not FC.train_eligible(lf, "fwd_ret", "2024-01-27", 5).loc[key1]  # cut 22 January
    assert not FC.train_eligible(lf, "fwd_ret", "2024-01-27", pd.Timedelta(days=5)).loc[key1]
    # the decision on 2 January consumed the 23 January open, so it is not eligible against the 23 January cut
    assert label_row(lf, "2024-01-02").label_end == utc("2024-01-23")
    assert not FC.train_eligible(lf, "fwd_ret", "2024-01-28", 5).loc[key2]
    # ml_lab's stated label end would admit a row whose value consumed that same 23 January open
    ml = L.labels(df)
    start = utc("2024-01-28")
    assert ml.loc[utc("2024-01-01"), "label_end"] < start - pd.Timedelta(days=L.EMBARGO_DAYS)
    # for every eligible row: consumed inputs <= label end < cut, and the horizon is exactly as specified
    late = utc("2024-02-20")
    for target in FC.LABEL_COLUMNS:
        ok = FC.train_eligible(lf, target, late, 5)
        v = lf.values[ok]
        assert len(v) and (v.label_last_input <= v.label_end).all() and (v.label_end < late - 5 * DAY).all()
        assert ((v.exit_open - v.entry_open) == 20 * DAY).all()
    with pytest.raises(FC.ContractError) as e:
        FC.train_eligible(lf.values, "fwd_ret", start, 5)              # only contract labels carry true label ends
    assert e.value.code == "NOT_LABELS"


def test_complete_bars_give_ml_lab_labels_exactly():
    df = walk(4, n=300)
    lf = FC.build_labels(bars({"X": df}))
    ml = L.labels(df)
    v = lf.values.xs("X", level="symbol").set_index("bar_open")
    ok = v.status == FC.OK
    assert ok.sum() == 300 - 21
    for c in ("fwd_ret", "y_up", "y_stress"):
        assert np.allclose(v.loc[ok, c], ml[c].reindex(v.index[ok]).astype(float), rtol=0, atol=1e-12)
    assert (v.loc[ok, "label_end"] == ml["label_end"].reindex(v.index[ok])).all()
    assert (v.loc[~ok, "status"] == FC.INSUFFICIENT_FUTURE).all()


# ------------------------------------------------------------------------- bars
def test_duplicate_bars_are_refused_whether_identical_or_conflicting():
    df = walk(1, n=50)
    same = pd.concat([df, df.iloc[[10]]], ignore_index=True)
    other = df.iloc[[10]].copy()
    other["Close"] *= 1.01
    other["High"] = np.maximum(other["High"], other["Close"])
    for bad in (same, pd.concat([df, other], ignore_index=True)):
        with pytest.raises(FC.ContractError) as e:
            FC.validate_bars("X", bad)
        assert e.value.code == "DUPLICATE_BAR" and df.timestamp[10][:10] in e.value.detail


@pytest.mark.parametrize("mutate,code", [
    (lambda d: d.assign(High=d.Close * 0.5), "INVALID_BAR"),
    (lambda d: d.assign(Volume=-1.0), "INVALID_BAR"),
    (lambda d: d.assign(Close=np.where(d.index == 7, np.nan, d.Close)), "INVALID_BAR"),
    (lambda d: d.assign(timestamp=d.timestamp.str.replace("T00:", "T01:")), "MISALIGNED_BAR"),
    (lambda d: d.assign(timestamp=["not a time"] * len(d)), "INVALID_TIMESTAMP"),
    (lambda d: d.drop(columns=["Low"]), "MISSING_COLUMN"),
    (lambda d: d.iloc[:0], "NO_BARS"),
])
def test_nonconforming_bars_are_refused_with_a_code(mutate, code):
    with pytest.raises(FC.ContractError) as e:
        FC.validate_bars("X", mutate(walk(1, n=30)))
    assert e.value.code == code


def test_missing_bars_are_recorded_and_order_and_timestamp_format_do_not_matter():
    df = walk(2, n=40, drop=["2023-01-10", "2023-01-11"])
    b = FC.validate_bars("X", df)
    assert b.missing == (utc("2023-01-10"), utc("2023-01-11"))
    assert len(b.grid) == 40 and b.present.sum() == 38 and b.grid.loc[utc("2023-01-10")].isna().all()
    assert b.meta()["missing_opens"] == ["2023-01-10T00:00:00+00:00", "2023-01-11T00:00:00+00:00"]
    ms = df.assign(timestamp=(pd.to_datetime(df.timestamp, utc=True) - FC.EPOCH) // pd.Timedelta(milliseconds=1))
    shuffled = df.sample(frac=1.0, random_state=3)
    for other in (ms, shuffled):
        o = FC.validate_bars("X", other)
        assert o.sha256 == b.sha256 and o.grid.equals(b.grid) and o.missing == b.missing
    changed = df.copy()
    changed.loc[5, "Volume"] += 1
    assert FC.validate_bars("X", changed).sha256 != b.sha256


def test_other_intervals_are_supported():
    df = walk(3, n=120, start="2023-01-01", freq="4h", drop=["2023-01-02 08:00"])
    b = FC.validate_bars("X", df, "4h")
    assert b.missing == (utc("2023-01-02 08:00"),)
    F = FC.build_features({"X": b}, [d for d in FC.DEFAULT_FEATURES if d.scope == "symbol"])
    gap = F.values.index.get_level_values("decision_time").to_numpy() - F.values.bar_open.to_numpy()
    assert (gap == np.timedelta64(4, "h")).all()
    with pytest.raises(FC.ContractError) as e:
        FC.validate_bars("X", df, "1d")
    assert e.value.code == "MISALIGNED_BAR"


# ------------------------------------------------------------------------- features
def test_features_match_ml_lab_definitions_when_no_bar_is_missing():
    raw = {"BTCUSDT": walk(1), "ETHUSDT": walk(2), "XRPUSDT": walk(3)}
    F = FC.build_features(bars(raw))
    btc = L._indexed(raw["BTCUSDT"])
    btc_ret = np.log(btc.Close / btc.Close.shift(1))
    cf = {s: L.coin_features(df, pd.Series(1.0, index=L._indexed(df).index), btc_ret) for s, df in raw.items()}
    mk = L.market_features(raw, cf)
    for s in raw:
        v = F.values.xs(s, level="symbol").set_index("bar_open")
        for d in FC.DEFAULT_FEATURES:
            ref = (cf[s] if d.scope == "symbol" else mk)[d.name].astype(float).reindex(v.index)
            assert v[d.name].notna().sum() > 100, d.name
            assert np.allclose(v[d.name], ref, equal_nan=True, rtol=0, atol=1e-12), (s, d.name)


def test_rows_are_indexed_by_decision_time_and_record_the_latest_consumed_input():
    raw = {"BTCUSDT": walk(1, drop=["2023-08-01"]), "ETHUSDT": walk(2, drop=["2023-05-10"])}
    F = FC.build_features(bars(raw))
    v = F.values
    assert v.index.names == ["decision_time", "symbol"] and v.index.is_monotonic_increasing
    t = v.index.get_level_values("decision_time")
    assert (t.to_numpy() == (v.bar_open + DAY).to_numpy()).all()
    known = v.available_at.notna().to_numpy()
    assert (v.available_at.to_numpy()[known] <= t.to_numpy()[known]).all()
    has = v[F.names].notna().any(axis=1)
    assert (v.input_last_open[has] == v.bar_open[has]).all() and v.input_last_open[~has].isna().all()
    assert (~has).sum() > 0                                                         # warm-up rows
    # no decision at a missing bar
    assert (utc("2023-05-11"), "ETHUSDT") not in v.index and (utc("2023-05-11"), "BTCUSDT") in v.index
    # the reference bar missing: market features are NaN that day, the symbol row and features stay
    eth = v.loc[(utc("2023-08-02"), "ETHUSDT")]
    assert np.isnan(eth.btc_ret_20) and not np.isnan(eth.ret_20) and not np.isnan(eth.breadth_ma50)


def test_windows_never_stitch_across_a_missing_bar():
    raw = {"ETHUSDT": walk(2, drop=["2023-05-10"])}
    defs = [d for d in FC.DEFAULT_FEATURES if d.scope == "symbol"]
    v = FC.build_features(bars(raw), defs).values.xs("ETHUSDT", level="symbol").set_index("bar_open")
    assert np.isnan(v.loc[utc("2023-05-15"), "ret_5"])                 # its calendar t-5 is the missing bar
    assert not np.isnan(v.loc[utc("2023-05-16"), "ret_5"])
    assert np.isnan(v.loc[utc("2023-05-30"), "ret_20"])
    assert not np.isnan(v.loc[utc("2023-05-29"), "ret_20"]) and not np.isnan(v.loc[utc("2023-05-31"), "ret_20"])
    # rolling windows covering the gap are NaN until it leaves the window
    assert v.loc[utc("2023-05-11"):utc("2023-11-25"), "ma200_dist"].isna().all()
    assert not np.isnan(v.loc[utc("2023-11-26"), "ma200_dist"])
    # ml_lab's positional window would report a six-calendar-day return as ret_5 here
    ml = L.coin_features(raw["ETHUSDT"], pd.Series(1.0, index=L._indexed(raw["ETHUSDT"]).index),
                         pd.Series(dtype=float))
    c = L._indexed(raw["ETHUSDT"]).Close
    assert ml.loc[utc("2023-05-15"), "ret_5"] == pytest.approx(np.log(c[utc("2023-05-15")] / c[utc("2023-05-09")]))


def test_prefix_invariance_with_gaps_late_listing_and_both_label_modes():
    raw = {"BTCUSDT": walk(1, drop=["2023-08-01"]), "ETHUSDT": walk(2, drop=["2023-05-10", "2023-05-11"]),
           "XRPUSDT": walk(3, n=300, start="2023-05-01")}
    cuts = ["2023-03-15", "2023-05-10", "2023-07-31", "2023-08-01", "2023-12-31", "2024-02-24"]
    for spec in (FC.LabelSpec(), DERIVED):
        rep = FC.check_prefix_invariance(raw, cuts, spec=spec)
        assert [c["cut"][:10] for c in rep["cuts"]] == cuts
        assert all(c["labels_known"] > 0 for c in rep["cuts"][1:])


def test_the_prefix_check_catches_a_feature_that_reads_ahead():
    def peek(g):
        return np.log(g["Close"].shift(-1) / g["Close"])

    leak = FC.FeatureDef(name="peek", version=1, scope="symbol", window=1, fn=peek)
    with pytest.raises(FC.ContractError) as e:
        FC.check_prefix_invariance({"X": walk(5, n=80)}, ["2023-02-10"], defs=[leak])
    assert e.value.code == "NOT_PREFIX_INVARIANT"


# ------------------------------------------------------------------------- separation and versions
def test_labels_are_stored_apart_from_features_and_aligned_only_on_request():
    raw = {"BTCUSDT": walk(1), "ETHUSDT": walk(2, drop=["2023-05-10"])}
    b = bars(raw)
    F, Lb = FC.build_features(b), FC.build_labels(b)
    assert not set(F.values.columns) & set(FC.LABEL_COLUMNS + FC.LABEL_META_COLUMNS[1:])
    assert not set(Lb.values.columns) & set(F.names)
    X, y, end = FC.aligned(F, Lb, "y_up")
    assert list(X.columns) == F.names and X.index.equals(y.index) and y.index.equals(end.index)
    assert y.name == "y_up"
    known = end.notna().to_numpy()
    assert (X.index.get_level_values("decision_time").to_numpy()[known] < end.to_numpy()[known]).all()
    test = FC.in_test_window(F, "2023-12-01", "2024-01-01")
    decided = F.values[test].index.get_level_values("decision_time")
    assert test.sum() == 62 and decided.min() == utc("2023-12-01") and decided.max() == utc("2023-12-31")
    with pytest.raises(FC.ContractError) as e:
        FC.aligned(Lb, F, "y_up")
    assert e.value.code == "NOT_FEATURES"
    bad = FC.FeatureDef(name="fwd_ret", version=1, scope="symbol", window=2, fn=FC.sym_log_return, params=(("n", 1),))
    with pytest.raises(FC.ContractError) as e:
        FC.build_features(b, [bad])
    assert e.value.code == "RESERVED_NAME"
    with pytest.raises(FC.ContractError) as e:
        FC.build_features({"ETHUSDT": b["ETHUSDT"]})
    assert e.value.code == "NO_REFERENCE"
    with pytest.raises(FC.ContractError) as e:
        FC.build_features({"X": b["ETHUSDT"]})
    assert e.value.code == "SYMBOL_MISMATCH"
    h4 = FC.validate_bars("BTCUSDT", walk(1, n=50, freq="4h"), "4h")
    with pytest.raises(FC.ContractError) as e:
        FC.build_features({"BTCUSDT": h4, "ETHUSDT": b["ETHUSDT"]})
    assert e.value.code == "INTERVAL_MISMATCH"


def test_outputs_are_versioned_deterministic_and_fingerprinted():
    raw = {"BTCUSDT": walk(1), "ETHUSDT": walk(2)}
    F1, F2 = FC.build_features(bars(raw)), FC.build_features(bars(raw))
    assert F1.values.equals(F2.values) and F1.meta == F2.meta
    assert F1.meta["contract"] == FC.CONTRACT_VERSION and F1.meta["interval"] == "1 days 00:00:00"
    assert F1.meta["feature_set_sha256"] == FC.feature_set_sha256()
    assert F1.meta["inputs"]["BTCUSDT"]["sha256"] == FC.validate_bars("BTCUSDT", raw["BTCUSDT"]).sha256
    d0 = FC.DEFAULT_FEATURES[0]
    bumped = (FC.FeatureDef(d0.name, 2, d0.scope, d0.window, d0.fn, d0.params),) + FC.DEFAULT_FEATURES[1:]
    other = (FC.FeatureDef(d0.name, 1, d0.scope, 11, d0.fn, (("n", 10),)),) + FC.DEFAULT_FEATURES[1:]
    shas = {FC.feature_set_sha256(), FC.feature_set_sha256(bumped), FC.feature_set_sha256(other)}
    assert len(shas) == 3
    assert FC.label_spec_sha256() != FC.label_spec_sha256(DERIVED) != FC.label_spec_sha256(FC.LabelSpec(horizon=10))
    L1 = FC.build_labels(bars(raw))
    assert L1.meta["label_spec_sha256"] == FC.label_spec_sha256() and L1.meta["spec"]["horizon"] == 20
    with pytest.raises(FC.ContractError) as e:
        FC.feature_set_sha256(FC.DEFAULT_FEATURES + FC.DEFAULT_FEATURES[:1])
    assert e.value.code == "DUPLICATE_FEATURE"


# ------------------------------------------------------------------------- input provenance at alignment
def ramp(slope, n=220, start="2024-01-01"):
    """Daily bars with midpoint 100 + slope * i: Open = Close = midpoint, High/Low one either side, Volume 1."""
    t = pd.date_range(start, periods=n, freq="D", tz="UTC")
    mid = 100.0 + slope * np.arange(n)
    return pd.DataFrame({"timestamp": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "Open": mid, "High": mid + 1, "Low": mid - 1,
                         "Close": mid, "Volume": 1.0})


def test_alignment_refuses_equal_indexes_built_from_different_inputs():
    a, b = bars({"BTCUSDT": ramp(1)}), bars({"BTCUSDT": ramp(2)})     # same 220 dates, different prices
    F, La, Lb = FC.build_features(a), FC.build_labels(a), FC.build_labels(b)
    assert F.values.index.equals(Lb.values.index) and len(F.values) == 220
    assert Lb.values.fwd_ret.notna().sum() == 199
    assert F.meta["inputs"]["BTCUSDT"]["sha256"] != Lb.meta["inputs"]["BTCUSDT"]["sha256"]
    for target in FC.LABEL_COLUMNS:
        with pytest.raises(FC.ContractError) as e:
            FC.aligned(F, Lb, target)
        assert e.value.code == "INPUT_MISMATCH" and "BTCUSDT" in e.value.detail
        assert a["BTCUSDT"].sha256[:12] in e.value.detail and b["BTCUSDT"].sha256[:12] in e.value.detail
    with pytest.raises(FC.ContractError) as e:
        FC.aligned(FC.build_features(b), La, "fwd_ret")              # and the other way round
    assert e.value.code == "INPUT_MISMATCH"
    # the same validated source aligns as before, and so does an equal source validated separately
    for feats in (F, FC.build_features(bars({"BTCUSDT": ramp(1)}))):
        X, y, end = FC.aligned(feats, La, "fwd_ret")
        assert len(X) == 220 and y.notna().sum() == 199 and X.index.equals(La.values.index)
        assert y.iloc[0] == pytest.approx(np.log(121 / 101))          # world A's opens, never world B's
    assert FC.joined_inputs(F, La, ["BTCUSDT"]) == {"BTCUSDT": a["BTCUSDT"].sha256}


def test_alignment_compares_the_inputs_of_the_joined_symbols_only():
    eth = walk(2)
    a = bars({"BTCUSDT": walk(1), "ETHUSDT": eth})
    b = bars({"BTCUSDT": walk(7), "ETHUSDT": eth})                    # another BTC, the same ETH
    F, Lb = FC.build_features(a), FC.build_labels(b)
    with pytest.raises(FC.ContractError) as e:
        FC.aligned(F, Lb, "y_up")
    assert e.value.code == "INPUT_MISMATCH" and "BTCUSDT" in e.value.detail and "ETHUSDT" not in e.value.detail
    # with the conflicting symbol's rows left out of the join, the shared symbol aligns, to exactly its own labels
    want_X, want_y, _ = FC.aligned(F, FC.build_labels(a), "y_up")
    eth_only = FC.select(Lb, Lb.values.index.get_level_values("symbol") == "ETHUSDT")
    for labels in (eth_only, FC.build_labels({"ETHUSDT": b["ETHUSDT"]})):   # a view, or labels of fewer symbols
        X, y, end = FC.aligned(F, labels, "y_up")
        assert set(X.index.get_level_values("symbol")) == {"ETHUSDT"} and len(X) == 420
        assert X.equals(want_X.loc[X.index]) and y.equals(want_y.loc[y.index])
    # no joined rows, nothing to compare: an empty result, never another source's values
    X, y, end = FC.aligned(F, FC.build_labels(bars({"BTCUSDT": ramp(1, start="2030-01-01")})), "y_up")
    assert len(X) == 0 and len(y) == 0 and len(end) == 0


def test_sliced_views_of_one_source_align_and_separately_sliced_bars_do_not():
    raw = {"BTCUSDT": walk(1), "ETHUSDT": walk(2, drop=["2023-05-10"])}
    b = bars(raw)
    F, Lb = FC.build_features(b), FC.build_labels(b)
    X, y, end = FC.aligned(F, Lb, "fwd_ret")
    # fold views: test rows of the features, train-eligible rows of the labels
    test = FC.in_test_window(F, "2023-12-01", "2024-01-01")
    train = FC.train_eligible(Lb, "fwd_ret", "2023-12-01", 5)
    Ft, Ltr = FC.select(F, test), FC.select(Lb, train)
    assert type(Ft) is FC.FeatureFrame and type(Ltr) is FC.LabelFrame
    assert Ft.meta == F.meta and Ft.meta is not F.meta and Ltr.meta == Lb.meta
    assert len(Ft.values) == 62 and len(F.values) == 839 and len(Ltr.values) == train.sum()   # originals untouched
    Xt, yt, _ = FC.aligned(Ft, Lb, "fwd_ret")
    assert Xt.equals(X[test.loc[X.index].to_numpy()]) and yt.equals(y.loc[Xt.index])
    Xr, yr, endr = FC.aligned(F, Ltr, "fwd_ret")
    assert len(Xr) == train.sum() and Xr.equals(X.loc[Xr.index]) and yr.notna().all()
    assert (endr < utc("2023-12-01") - 5 * DAY).all()
    assert len(FC.aligned(Ft, Ltr, "fwd_ret")[0]) == 0               # test and train rows never overlap
    assert len(FC.aligned(FC.select(F, test.to_numpy()), Lb, "fwd_ret")[0]) == 62    # a plain boolean array
    # bars cut before validation are another validated source, although every shared bar is equal
    early = bars({s: df[pd.to_datetime(df.timestamp, utc=True) < utc("2024-01-01")] for s, df in raw.items()})
    Fe = FC.build_features(early)
    assert Fe.values.equals(F.values.loc[Fe.values.index])
    with pytest.raises(FC.ContractError) as e:
        FC.aligned(Fe, Lb, "fwd_ret")
    assert e.value.code == "INPUT_MISMATCH" and "BTCUSDT" in e.value.detail and "ETHUSDT" in e.value.detail
    for bad in (test.iloc[:-1], test.astype(float), np.ones(len(F.values) - 1, bool), test.sort_index(ascending=False)):
        with pytest.raises(FC.ContractError) as e:
            FC.select(F, bad)
        assert e.value.code == "BAD_SELECTION"
    with pytest.raises(FC.ContractError) as e:
        FC.select(F.values, test)
    assert e.value.code == "NOT_A_CONTRACT_FRAME"


def test_alignment_needs_recorded_provenance_of_this_contract_version():
    b = bars({"BTCUSDT": walk(1), "ETHUSDT": walk(2)})
    F, Lb = FC.build_features(b), FC.build_labels(b)

    def with_meta(frame, **changes):
        return type(frame)(values=frame.values, meta={**frame.meta, **changes})

    one = {"BTCUSDT": F.meta["inputs"]["BTCUSDT"]}
    cases = [
        (with_meta(F, inputs=None), Lb, "NO_PROVENANCE"),
        (F, with_meta(Lb, inputs=one), "NO_PROVENANCE"),               # ETH rows without a recorded fingerprint
        (with_meta(F, inputs={**F.meta["inputs"], "ETHUSDT": {"sha256": "abc"}}), Lb, "NO_PROVENANCE"),
        (with_meta(F, inputs={**F.meta["inputs"], "ETHUSDT": "x"}), Lb, "NO_PROVENANCE"),
        (with_meta(F, contract="of2.i2.feature_label_contract.v0"), Lb, "CONTRACT_MISMATCH"),
        (F, with_meta(Lb, contract=None), "CONTRACT_MISMATCH"),
    ]
    for feats, labels, code in cases:
        with pytest.raises(FC.ContractError) as e:
            FC.aligned(feats, labels, "fwd_ret")
        assert e.value.code == code, code
    with pytest.raises(FC.ContractError) as e:
        FC.joined_inputs(F, Lb, ["BTCUSDT", "SOLUSDT"])
    assert e.value.code == "NO_PROVENANCE" and "SOLUSDT" in e.value.detail
    assert FC.joined_inputs(F, Lb, []) == {}
    assert FC.joined_inputs(F, Lb, ["ETHUSDT", "BTCUSDT", "ETHUSDT"]) == {s: b[s].sha256 for s in b}


# ------------------------------------------------------------------------- research-only boundary
def test_the_module_is_pure_research_code_with_only_offline_research_consumers():
    path = os.path.join(ROOT, "research", "feature_contract.py")
    src = open(path, encoding="utf-8").read()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert mods <= {"__future__", "hashlib", "inspect", "json", "dataclasses", "typing", "numpy", "pandas"}, mods
    for bad in ("open(", "requests", "urllib", "socket", "place_order", "API_SECRET", "allow_trading",
                "LIVE_TRADING_LOCKED", "os.environ", "to_csv", "to_parquet", "state/"):
        assert bad not in src, bad
    users = []
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in (".git", ".venv", "venv", "__pycache__", "tests", "state", "data")]
        for fn in files:
            if fn.endswith(".py") and fn != "feature_contract.py":
                text = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if re.search(r"^\s*(from|import)\s+(research\.)?feature_contract\b", text, re.M):
                    users.append(os.path.relpath(os.path.join(d, fn), ROOT))
    assert sorted(users) == [os.path.join("research", "fold_forecast.py"),
                             os.path.join("research", "market_context_report.py")]
