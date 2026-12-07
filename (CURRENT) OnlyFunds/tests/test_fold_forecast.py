"""I3 out-of-fold forecasts: fold plan, purged past-only training, fold-local fits, leakage, identities, artifact.

Offline and synthetic only (seeded random-walk bars). ``research/ml_lab.py`` is imported read-only, as the
reference for the two fixed estimators and for the embargo, horizon and minimum-training constants.
"""
import ast
import copy
import functools
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))
import feature_contract as FC  # noqa: E402
import fold_forecast as FF  # noqa: E402
import ml_lab as L  # noqa: E402

DAY = pd.Timedelta(days=1)
PLAN = [("F2022H2", "2022-07-01", "2023-01-01"), ("F2023H1", "2023-01-01", "2023-07-01"),
        ("F2023H2", "2023-07-01", "2024-01-01"), ("F2024", "2024-01-01", "2024-07-01")]
FIXED = ("keys_sha256", "matrix_sha256")              # of a fold record's "train"
FOLD_FIXED = ("status", "fitted", "transform_sha256", "model_sha256", "forecast_sha256",
              "inputs_closed_before_test_end")
SYMBOL_DEFS = [d for d in FC.DEFAULT_FEATURES if d.name in ("ret_5", "ret_20")]


def utc(s):
    return pd.Timestamp(s, tz="UTC")


def walk(seed, n=900, start="2022-01-01", drop=(), drift=0.0, sigma=0.02):
    """Seeded random-walk OHLCV bars (ISO timestamps); ``drop`` removes bars by open time."""
    r = np.random.default_rng(seed)
    t = pd.date_range(start, periods=n, freq="D", tz="UTC")
    c = 100 * np.exp(np.cumsum(r.normal(drift, sigma, n)))
    o = np.r_[100.0, c[:-1]] * np.exp(r.normal(0, sigma * 0.15, n))
    h = np.maximum(o, c) * (1 + np.abs(r.normal(0, sigma * 0.5, n)))
    lo = np.minimum(o, c) * (1 - np.abs(r.normal(0, sigma * 0.5, n)))
    df = pd.DataFrame({"timestamp": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "Open": o, "High": h, "Low": lo, "Close": c,
                       "Volume": r.uniform(1e3, 2e3, n)})
    return df[~t.isin(pd.DatetimeIndex([utc(d) for d in drop]))].reset_index(drop=True)


def opens(df):
    return pd.to_datetime(df.timestamp, utc=True)


def scaled_from(df, start, seed):
    """Every price of the bars opening at or after ``start`` multiplied by a random factor (bars stay valid)."""
    out = df.copy()
    late = (opens(out) >= utc(start)).to_numpy()
    k = np.random.default_rng(seed).uniform(0.6, 1.6, int(late.sum()))
    for c in ("Open", "High", "Low", "Close"):
        out.loc[late, c] = out.loc[late, c].to_numpy() * k
    return out


def extended(df, days, seed):
    """The same bars followed by ``days`` new daily bars continuing from the last close."""
    r = np.random.default_rng(seed)
    t = pd.date_range(opens(df).iloc[-1] + DAY, periods=days, freq="D")
    c = df.Close.iloc[-1] * np.exp(np.cumsum(r.normal(0, 0.02, days)))
    o = np.r_[df.Close.iloc[-1], c[:-1]]
    more = pd.DataFrame({"timestamp": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "Open": o, "High": np.maximum(o, c) * 1.01,
                         "Low": np.minimum(o, c) * 0.99, "Close": c, "Volume": r.uniform(1e3, 2e3, days)})
    return pd.concat([df, more], ignore_index=True)


def reopened_from(df, start, seed):
    """Only the Open of the bars opening at or after ``start`` moved (inside Low..High). The default features
    read Close and Volume, so this changes labels and nothing else."""
    out = df.copy()
    late = (opens(out) >= utc(start)).to_numpy()
    u = np.random.default_rng(seed).uniform(0.05, 0.95, int(late.sum()))
    out.loc[late, "Open"] = out.loc[late, "Low"].to_numpy() + u * (out.loc[late, "High"] - out.loc[late, "Low"]).to_numpy()
    return out


def base_raw():
    return {"BTCUSDT": walk(1), "ETHUSDT": walk(2, drop=["2022-12-20"]),
            "XRPUSDT": walk(3, n=657, start="2022-09-01")}


def bars(raw):
    return {s: FC.validate_bars(s, df) for s, df in raw.items()}


def forecast(raw, plan=PLAN, **kw):
    return FF.run(bars(raw), plan, data_role=FF.SYNTHETIC, **kw)


@functools.lru_cache(maxsize=None)
def base():
    return forecast(base_raw())


def rec(artifact, fold, model="ridge_fwd_ret"):
    return next(r for r in artifact["folds"] if r["fold"] == fold and r["model_id"] == model)


def same_fold(a, b, fold):
    for m in ("ridge_fwd_ret", "logit_y_up"):
        ra, rb = rec(a, fold, m), rec(b, fold, m)
        if any(ra[k] != rb[k] for k in FOLD_FIXED) or any(ra["train"][k] != rb["train"][k] for k in FIXED):
            return False
    return True


def reseal(a):
    """Recompute every hash of an edited artifact, so a test reaches the checks behind the seal."""
    rows = a["forecasts"]["rows"]
    a["spec_sha256"] = FF._sha(FF._canonical(a["spec"]))
    a["values_sha256"] = FF._values_sha(rows)
    a["labels_sha256"] = FF._sha(FF._canonical(a["evaluation_labels"]["rows"]))
    for r in a["folds"]:
        mine = [x for x in rows if (x[2], x[0]) == (r["fold"], r["model_id"])]
        r["forecast_sha256"] = FF._values_sha(mine)
        r["test"]["rows"], r["test"]["forecasts"] = len(mine), sum(1 for x in mine if x[5] == FF.FORECAST)
    a["coverage"] = FF._coverage(a["folds"])
    a["sha256"] = FF._sha(FF._canonical({k: v for k, v in a.items() if k != "sha256"}))
    return a


def refused(code, fn, *args, **kw):
    with pytest.raises(FC.ContractError) as e:
        fn(*args, **kw)
    assert e.value.code == code, (e.value.code, e.value.detail)
    return e.value


# ------------------------------------------------------------------------- fold plan
def test_the_fold_plan_is_ordered_disjoint_and_half_open():
    plan = FF.fold_plan(PLAN)
    assert [f.name for f in plan] == ["F2022H2", "F2023H1", "F2023H2", "F2024"]
    assert all(a.test_end == b.test_start for a, b in zip(plan, plan[1:]))          # touching windows are disjoint
    assert plan[0].test_start == utc("2022-07-01")                                  # no zone: read as UTC
    sydney = FF.fold_plan([("a", "2024-01-01T11:00:00+11:00", "2024-02-01T00:00:00Z")])[0]
    assert sydney.test_start == utc("2024-01-01") and sydney.describe()["test_start"] == "2024-01-01T00:00:00+00:00"
    assert FF.fold_plan(plan) == plan and FF.fold_plan([f.describe() for f in plan]) == plan
    a, b = ("a", "2024-01-01", "2024-02-01"), ("b", "2024-02-01", "2024-03-01")
    for bad, code in [
        ([a, ("a", "2024-02-01", "2024-03-01")], "DUPLICATE_FOLD"),
        ([a, ("b", "2024-01-31", "2024-03-01")], "FOLD_OVERLAP"),                   # one shared day
        ([a, ("b", "2024-01-01", "2024-02-01")], "FOLD_OVERLAP"),                   # the same window twice
        ([b, a], "FOLD_ORDER"),
        ([("a", "2024-02-01", "2024-02-01")], "EMPTY_FOLD"),
        ([("a", "2024-02-02", "2024-02-01")], "EMPTY_FOLD"),
        ([], "NO_FOLDS"), ([("", "2024-01-01", "2024-02-01")], "BAD_FOLD"), ([("a", "2024-01-01")], "BAD_FOLD"),
        ([("a", "not a time", "2024-02-01")], "BAD_TIME"), ([("a", None, "2024-02-01")], "BAD_TIME"),
    ]:
        refused(code, FF.fold_plan, bad)


def test_every_key_is_in_exactly_one_fold_and_the_year_boundary_follows_the_bar_close():
    a = base()
    f = FF.forecast_frame(a)
    assert f.index.is_unique and len(f) == len(a["forecasts"]["rows"])
    plan = {x.name: x for x in FF.fold_plan(PLAN)}
    t = f.index.get_level_values("decision_time")
    for name, x in plan.items():
        mine = (f["fold"] == name).to_numpy()
        assert ((t[mine] >= x.test_start) & (t[mine] < x.test_end)).all()
        assert not (((t >= x.test_start) & (t < x.test_end)) & ~mine).any()         # and no such row is elsewhere
    # every held-out feature row of the plan is present once per model, forecast or not
    F = FC.build_features(bars(base_raw())).values
    ft = F.index.get_level_values("decision_time")
    inside = F[(ft >= utc("2022-07-01")) & (ft < utc("2024-07-01"))]
    for m in ("ridge_fwd_ret", "logit_y_up"):
        assert f.xs(m, level="model_id").index.equals(inside.index)
    # the 31 December bar is decided at its close, 1 January 00:00 UTC: it belongs to the fold starting then
    row = f.loc[("ridge_fwd_ret", utc("2024-01-01"), "BTCUSDT")]
    assert row.fold == "F2024" and row.feature_input_last_open == utc("2023-12-31") and row.status == FF.FORECAST
    assert f.loc[("ridge_fwd_ret", utc("2023-12-31"), "BTCUSDT")].fold == "F2023H2"
    assert f.loc[("ridge_fwd_ret", utc("2023-07-01"), "BTCUSDT")].fold == "F2023H2"   # start is inside, end is not
    assert f.loc[("ridge_fwd_ret", utc("2023-06-30"), "BTCUSDT")].fold == "F2023H1"


# ------------------------------------------------------------------------- training
def test_training_is_past_only_expanding_and_strictly_before_the_embargo_cut():
    a, b = base(), bars(base_raw())
    assert FF.EMBARGO == pd.Timedelta(days=L.EMBARGO_DAYS) and FF.MIN_TRAIN_ROWS == L.MIN_TRAIN_ROWS
    assert FF.LABEL_SPEC.horizon == L.HORIZON and FF.LABEL_SPEC.require_complete_window
    F, Lb = FC.build_features(b), FC.build_labels(b)
    complete = F.values[F.names].notna().all(axis=1)
    previous = None
    for fold in ("F2023H1", "F2023H2", "F2024"):
        r = rec(a, fold)
        start = utc(r["test_start"])
        cut = start - 5 * DAY
        assert r["embargo_cut"] == cut.isoformat() and r["status"] == FF.FITTED
        # the admitted rows, recomputed here from the contract alone
        lv = Lb.values
        want = lv[lv.fwd_ret.notna() & (lv.label_end < cut) & complete.reindex(lv.index, fill_value=False)]
        tr = r["train"]
        assert tr["admitted"] == len(want) and tr["keys_sha256"] == FF._sha(
            FF._canonical([[t.isoformat(), s] for t, s in want.index]))
        # daily bars, 20-bar horizon: the label of the decision at t ends at t + 20 days, so the last admitted
        # decision is 26 days before the fold and its label ends the day before the cut. On the cut is too late
        assert utc(tr["latest_label_end"]) == cut - DAY == want.label_end.max() < cut
        assert utc(tr["last_decision"]) == start - 26 * DAY
        assert (start - 25 * DAY, "BTCUSDT") not in want.index and (start - 26 * DAY, "BTCUSDT") in want.index
        assert lv.loc[(start - 25 * DAY, "BTCUSDT"), "label_end"] == cut            # known, but not strictly before
        assert tr["candidates"] == int((lv.index.get_level_values("decision_time") < start).sum())
        assert tr["candidates"] == tr["admitted"] + sum(tr["omitted"].values())
        # the purged rows: 25 decisions per symbol. In the first fold 15 of ETH's fall in its rejected windows
        # (or on its missing bar) and are counted there instead
        assert tr["omitted"][FF.NOT_BEFORE_CUT] == (60 if fold == "F2023H1" else 75)
        if previous is not None:                                                    # expanding: nothing is dropped
            assert set(previous.index) < set(want.index) and tr["first_decision"] == previous_first
        previous, previous_first = want, tr["first_decision"]
    assert rec(a, "F2023H1")["train"]["omitted"][f"{FF.TARGET_MISSING}:{FC.MISSING_BAR}"] == 21   # ETH, 20 December


def test_a_missing_bar_near_the_purge_cutoff_removes_its_labels_and_stretches_nothing():
    plan = [("F2024", "2024-01-01", "2024-03-01")]                                  # cut 27 December 2023
    whole = forecast({"BTCUSDT": walk(5, n=700, start="2022-06-01")}, plan)
    gap = forecast({"BTCUSDT": walk(5, n=700, start="2022-06-01", drop=["2023-12-20"])}, plan)
    w, g = rec(whole, "F2024")["train"], rec(gap, "F2024")["train"]
    assert w["latest_label_end"] == "2023-12-26T00:00:00+00:00" and w["last_decision"] == "2023-12-06T00:00:00+00:00"
    # every window holding 20 December is rejected: decisions of 30 November .. 20 December. The latest label
    # that is left ends on 19 December; no later bar stands in for the missing one
    assert g["latest_label_end"] == "2023-12-19T00:00:00+00:00" and g["last_decision"] == "2023-11-29T00:00:00+00:00"
    assert g["admitted"] == w["admitted"] - 7 and f"{FF.TARGET_MISSING}:{FC.MISSING_BAR}" not in w["omitted"]
    assert g["omitted"][f"{FF.TARGET_MISSING}:{FC.MISSING_BAR}"] == 21
    assert g["omitted"][FF.NOT_BEFORE_CUT] == w["omitted"][FF.NOT_BEFORE_CUT] - 14 - 1   # and no 21 December row
    # coverage loss of the strict calendar windows: the 200-day feature holds the gap for the whole test window
    assert rec(whole, "F2024")["test"] == {"rows": 60, "forecasts": 60, "omitted": {}}
    assert rec(gap, "F2024")["test"] == {"rows": 60, "forecasts": 0, "omitted": {FF.FEATURE_INCOMPLETE: 60}}
    f = FF.forecast_frame(gap)
    assert f.forecast.isna().all() and f.forecast_available_at.isna().all()         # never a default forecast


def test_folds_without_enough_training_or_with_one_class_are_refused_with_the_reason():
    a = base()
    for m in ("ridge_fwd_ret", "logit_y_up"):
        r = rec(a, "F2022H2", m)
        assert (r["status"], r["refusal"], r["fitted"], r["model_sha256"]) == (FF.REFUSED, FF.INSUFFICIENT_TRAINING,
                                                                               None, None)
        assert r["train"]["admitted"] < FF.MIN_TRAIN_ROWS and r["test"]["forecasts"] == 0
        assert r["test"]["omitted"] == {f"{FF.FOLD_REFUSED}:{FF.INSUFFICIENT_TRAINING}": r["test"]["rows"]}
        assert a["coverage"][m]["folds_refused"] == {FF.INSUFFICIENT_TRAINING: 1}
    f = FF.forecast_frame(a)
    early = f[f.fold == "F2022H2"]
    assert len(early) and early.forecast.isna().all() and (early.status != FF.FORECAST).all()
    # the boundary: 50 admitted rows fit, 49 do not. One symbol, 60-day warm-up, label end 20 days after decision
    raw = {"BTCUSDT": walk(8, n=400, start="2023-01-01")}
    defs = [d for d in FC.DEFAULT_FEATURES if d.name in ("ret_5", "ret_20", "ret_60")]
    for start, n, status in (("2023-05-17", 50, FF.FITTED), ("2023-05-16", 49, FF.REFUSED)):
        r = rec(forecast(raw, [("f", start, "2023-09-01")], defs=defs), "f")
        assert (r["train"]["admitted"], r["status"]) == (n, status)
    # one class: a steadily rising world makes every 20-day return exceed the cost, so y_up is always 1
    up = {"BTCUSDT": walk(9, n=400, start="2023-01-01", drift=0.01, sigma=0.001)}
    one = forecast(up, [("f", "2023-07-01", "2023-10-01")], defs=SYMBOL_DEFS)
    logit, ridge = rec(one, "f", "logit_y_up"), rec(one, "f", "ridge_fwd_ret")
    assert (logit["status"], logit["refusal"]) == (FF.REFUSED, FF.ONE_CLASS)
    assert logit["train"]["class_counts"] == {"1": logit["train"]["admitted"]} and logit["train"]["admitted"] > 100
    assert logit["test"]["omitted"] == {f"{FF.FOLD_REFUSED}:{FF.ONE_CLASS}": 92} and logit["test"]["forecasts"] == 0
    assert ridge["status"] == FF.FITTED and ridge["test"]["forecasts"] == 92        # refusal is per fold and model
    FF.verify(one)


def test_the_fits_are_the_reference_estimators_trained_inside_the_fold():
    assert repr(FF.make_ridge().get_params()) == repr(L.make_model("ridge").get_params())
    assert repr(FF.make_logit().get_params()) == repr(L.make_model("logit").get_params())
    a, b = base(), bars(base_raw())
    F, Lb = FC.build_features(b), FC.build_labels(b)
    f = FF.forecast_frame(a)
    for model_id, kind, target in (("ridge_fwd_ret", "ridge", "fwd_ret"), ("logit_y_up", "logit", "y_up")):
        for fold in ("F2023H1", "F2024"):
            r = rec(a, fold, model_id)
            X, y, _ = FC.aligned(F, FC.select(Lb, FC.train_eligible(Lb, target, r["test_start"], 5)), target)
            est, n = L.fit(kind, X, y)                                # ml_lab drops incomplete rows and fits
            assert n == r["train"]["admitted"]
            held = FC.select(F, FC.in_test_window(F, r["test_start"], r["test_end"])).values[F.names]
            ref = L.predict(kind, est, held)
            got = f.xs(model_id, level="model_id").loc[held.index, "forecast"]
            assert got.notna().sum() == r["test"]["forecasts"] > 100
            assert np.allclose(got.to_numpy(), ref.to_numpy(), equal_nan=True, rtol=0, atol=1e-10)
            scaler = est.steps[0][1]                                  # the transform was fitted on those rows only
            assert np.allclose(r["fitted"]["mean"], X.dropna().mean().to_numpy(), rtol=0, atol=1e-12)
            assert np.allclose(r["fitted"]["mean"], scaler.mean_, rtol=0, atol=1e-12)
    p = f.xs("logit_y_up", level="model_id").forecast.dropna()
    assert ((p > 0) & (p < 1)).all()


def test_a_forecast_depends_only_on_its_own_row_and_the_fitted_parameters():
    fitted = rec(base(), "F2024", "logit_y_up")["fitted"]
    z = np.random.default_rng(0).normal(0, 1, (257, len(fitted["coef"])))
    for kind in ("regression", "classification"):
        full = FF.predict_rows(kind, fitted, z)
        for rows in ([0], [5, 3], list(range(100, 257)), list(range(256, -1, -1))):
            assert np.array_equal(FF.predict_rows(kind, fitted, z[rows]), full[rows])
    big = FF.predict_rows("classification", fitted, z * 1e6)
    assert np.isfinite(big).all() and ((big >= 0) & (big <= 1)).all()


# ------------------------------------------------------------------------- held-out rows and coverage
def test_held_out_rows_are_forecast_before_their_labels_mature_and_coverage_is_reported_apart():
    a = base()
    f, lab = FF.forecast_frame(a), FF.label_frame(a)
    assert f.index.equals(lab.index)
    assert not set(f.columns) & {"label_value", "label_end", "label_status"}        # labels are stored apart
    r = rec(a, "F2024")
    assert r["test_window_complete"] is False and rec(a, "F2023H2")["test_window_complete"] is True
    made = (f.fold == "F2024") & (f.status == FF.FORECAST)
    unmatured = made & lab.label_value.isna()
    assert unmatured.sum() == 2 * 63 and set(lab.label_status[unmatured]) == {FC.INSUFFICIENT_FUTURE}
    assert f.forecast[unmatured].notna().all() and lab.label_end[unmatured].isna().all()
    for m in ("ridge_fwd_ret", "logit_y_up"):
        r = rec(a, "F2024", m)
        assert r["label_coverage"]["forecasts_without_label"] == {FC.INSUFFICIENT_FUTURE: 63}
        assert r["label_coverage"]["forecasts_with_label"] == r["test"]["forecasts"] - 63
        c = a["coverage"][m]
        assert c["test_rows"] == c["forecasts"] + sum(c["omitted"].values())
        assert c["forecasts"] == c["forecasts_with_label"] + sum(c["forecasts_without_label"].values())
        assert c["omitted"][FF.FEATURE_INCOMPLETE] > 150                # ETH after its gap, XRP while warming up
    # a row without complete features has no forecast and no publication time, whatever its label
    blank = f.status == FF.FEATURE_INCOMPLETE
    assert blank.sum() and f.forecast[blank].isna().all() and f.forecast_available_at[blank].isna().all()
    assert lab.label_value[blank].notna().any()
    # what I4 may train a combiner on for the last fold: earlier out-of-fold forecasts whose label had ended
    # before that fold's own embargo cut. They are all from earlier folds
    cut = utc("2024-01-01") - FF.EMBARGO
    usable = f[(f.status == FF.FORECAST).to_numpy() & (lab.label_end < cut).to_numpy()]
    assert len(usable) > 500 and set(usable.fold) == {"F2023H1", "F2023H2"}
    assert (usable.index.get_level_values("decision_time") < cut - 20 * DAY + DAY).all()


def test_the_close_open_boundary_is_recorded_and_the_artifact_grants_no_fill():
    a, b = base(), bars(base_raw())
    f = FF.forecast_frame(a)
    t = utc("2024-01-01")                                             # close of the 31 December bar
    key = ("ridge_fwd_ret", t, "BTCUSDT")
    row = f.loc[key]
    assert row.feature_available_at == t and row.forecast_available_at == t
    made = f[f.status == FF.FORECAST]
    assert (made.forecast_available_at == made.index.get_level_values("decision_time")).all()
    assert (made.feature_available_at <= made.forecast_available_at).all()
    # the next bar opens at that same timestamp, and the label enters at that open
    assert b["BTCUSDT"].grid.index[b["BTCUSDT"].grid.index == t].size == 1
    assert FC.build_labels(b).values.loc[(t, "BTCUSDT"), "entry_open"] == t
    # so the forecast is not known strictly before that open; it is one instant later
    assert key not in FF.known_strictly_before(a, t).index
    assert key in FF.known_strictly_before(a, t + pd.Timedelta(1, "ns")).index
    assert (FF.known_strictly_before(a, t).forecast_available_at < t).all()
    assert a["execution"]["grants_simulated_fill"] is False and a["execution"]["fill_rule"] is None
    assert a["times"]["forecast_available_at"]["rule"] == FF.AVAILABILITY_RULE == a["spec"]["forecast_availability_rule"]
    assert a["evidence"]["eligible_forward_observation"] is False and a["evidence"]["data_role"] == "SYNTHETIC"
    for section, field in (("execution", "grants_simulated_fill"), ("evidence", "eligible_forward_observation")):
        bad = copy.deepcopy(a)
        bad[section][field] = True
        refused("ARTIFACT_INVALID", FF.verify, reseal(bad))


# ------------------------------------------------------------------------- determinism
def test_a_rerun_and_any_input_order_give_the_same_artifact():
    a, raw = base(), base_raw()
    assert forecast(raw) == a
    shuffled = {s: raw[s].sample(frac=1.0, random_state=i) for i, s in enumerate(reversed(list(raw)))}
    assert list(shuffled) != list(raw) and forecast(shuffled) == a
    ms = {s: df.assign(timestamp=(opens(df) - FC.EPOCH) // pd.Timedelta(milliseconds=1)) for s, df in raw.items()}
    assert forecast(ms) == a
    # a run label is sealed with the artifact but is no part of the specification or of the forecast identity
    stamped = forecast(raw, created_utc="2026-11-14T02:00:00+00:00")
    other = forecast(raw, created_utc="2026-11-15T02:00:00+00:00")
    assert stamped["run"] == {"created_utc": "2026-11-14T02:00:00+00:00"} and a["run"] == {"created_utc": None}
    assert len({a["sha256"], stamped["sha256"], other["sha256"]}) == 3
    for k in ("values_sha256", "labels_sha256", "spec_sha256", "folds", "inputs", "forecasts"):
        assert stamped[k] == a[k] == other[k]


# ------------------------------------------------------------------------- leakage
def test_bars_after_a_fold_cannot_change_its_training_its_fit_or_its_forecasts():
    a, raw = base(), base_raw()
    # the bar opening on 31 December closes at the end of F2023H2 and is decided in F2024: change it and all later
    # bars, and add 40 more days of history
    later = {s: scaled_from(df, "2023-12-31", seed=11) for s, df in raw.items()}
    longer = {s: extended(df, 40, seed=13 + i) for i, (s, df) in enumerate(raw.items())}
    assert all(longer[s].iloc[:len(raw[s])].equals(raw[s]) and len(longer[s]) == len(raw[s]) + 40 for s in raw)
    for other in (forecast(later), forecast(longer)):
        assert other["inputs"]["feature_inputs"] != a["inputs"]["feature_inputs"]   # the full fingerprints moved
        for fold in ("F2022H2", "F2023H1", "F2023H2"):
            assert same_fold(a, other, fold), fold
    assert not same_fold(a, forecast(later), "F2024")                               # control: the change is real
    # extended history: the last fold keeps its fit, forecasts the new rows, and more labels mature
    ext = forecast(longer)
    for m in ("ridge_fwd_ret", "logit_y_up"):
        old, new = rec(a, "F2024", m), rec(ext, "F2024", m)
        assert old["fitted"] == new["fitted"] and old["train"]["matrix_sha256"] == new["train"]["matrix_sha256"]
        assert new["test"]["forecasts"] == old["test"]["forecasts"] + 11 * 3   # decisions 20 .. 30 June
        assert new["label_coverage"]["forecasts_with_label"] > old["label_coverage"]["forecasts_with_label"]
    fa, fe = FF.forecast_frame(a), FF.forecast_frame(ext)
    assert fe.loc[fa.index].equals(fa)                                              # every earlier row, bit for bit
    # a change in the middle of a test window: the fit and every forecast decided before it are unchanged
    mid = forecast({s: scaled_from(df, "2023-10-01", seed=12) for s, df in raw.items()})
    for m in ("ridge_fwd_ret", "logit_y_up"):
        assert rec(a, "F2023H2", m)["fitted"] == rec(mid, "F2023H2", m)["fitted"]
        assert rec(a, "F2023H2", m)["forecast_sha256"] != rec(mid, "F2023H2", m)["forecast_sha256"]
    fm = FF.forecast_frame(mid)
    t = fa.index.get_level_values("decision_time")
    before = np.asarray(t <= utc("2023-10-01"))                       # decided at the close of 30 September or earlier
    assert fm[before].equals(fa[before]) and before.sum() > 1000
    after = (fa.fold == "F2023H2").to_numpy() & ~before & (fa.status == FF.FORECAST).to_numpy()
    assert (fm.forecast[after] != fa.forecast[after]).mean() > 0.9


def test_held_out_labels_cannot_change_a_fold():
    a, raw = base(), base_raw()
    # move only the Open of every bar from F2023H2's embargo cut on: features are untouched, every label that
    # consumed one of those opens changes
    cut = "2023-06-26"
    moved = forecast({s: reopened_from(df, cut, seed=21) for s, df in raw.items()})
    assert moved["labels_sha256"] != a["labels_sha256"]
    la, lm = FF.label_frame(a), FF.label_frame(moved)
    held = (FF.forecast_frame(a).fold == "F2023H2").to_numpy()
    assert (la.label_value[held] != lm.label_value[held]).sum() > 500               # its held-out labels changed
    for m in ("ridge_fwd_ret", "logit_y_up"):
        for fold in ("F2023H1", "F2023H2"):                                         # neither fit nor forecast did
            ra, rm = rec(a, fold, m), rec(moved, fold, m)
            assert ra["fitted"] == rm["fitted"] and ra["forecast_sha256"] == rm["forecast_sha256"]
            assert all(ra["train"][k] == rm["train"][k] for k in FIXED) and ra["train"] == rm["train"]
        # control: the next fold trains on those labels, so it must change
        assert rec(a, "F2024", m)["train"]["matrix_sha256"] != rec(moved, "F2024", m)["train"]["matrix_sha256"]
        assert rec(a, "F2024", m)["train"]["keys_sha256"] == rec(moved, "F2024", m)["train"]["keys_sha256"]
    fa, fm = FF.forecast_frame(a), FF.forecast_frame(moved)
    early = (fa.fold != "F2024").to_numpy()
    assert fm[early].equals(fa[early])
    # the bars themselves differ, so the fold's point-in-time inputs do, and a replay on them is refused
    assert rec(a, "F2023H2")["inputs_closed_before_test_end"] != rec(moved, "F2023H2")["inputs_closed_before_test_end"]
    refused("INPUT_MISMATCH", FF.replay, a, bars({s: reopened_from(df, cut, seed=21) for s, df in raw.items()}))


def test_past_only_control_a_truncated_history_reproduces_the_folds_and_a_changed_past_does_not():
    a, raw = base(), base_raw()
    plan = PLAN[:3]
    upto = forecast({s: df[opens(df) < utc("2023-12-31")] for s, df in raw.items()}, plan)   # nothing after F2023H2
    full = forecast(raw, plan)
    assert upto["values_sha256"] == full["values_sha256"] and upto["spec_sha256"] == full["spec_sha256"]
    assert upto["inputs"] != full["inputs"] and upto["labels_sha256"] != full["labels_sha256"]
    for fold, _, _ in plan:
        assert same_fold(upto, full, fold) and same_fold(full, a, fold)
    assert FF.forecast_frame(upto).equals(FF.forecast_frame(full))
    assert rec(upto, "F2023H2")["label_coverage"]["forecasts_with_label"] \
        < rec(full, "F2023H2")["label_coverage"]["forecasts_with_label"]
    # the artifact made from the past alone replays on the longer history (and the reverse)
    assert FF.replay(upto, bars(raw)) == {"reproduced": True, "values_sha256": upto["values_sha256"],
                                         "full_inputs_identical": False, "labels_identical": False,
                                         "software_identical": True}
    assert FF.replay(full, bars(raw))["full_inputs_identical"] is True
    # positive control: one changed close in the past is seen by every fold that could have used it
    changed = {s: df.copy() for s, df in raw.items()}
    i = int(np.flatnonzero(opens(changed["BTCUSDT"]) == utc("2023-03-01"))[0])
    changed["BTCUSDT"].loc[i, ["High", "Close"]] *= 1.2
    c = forecast(changed, plan)
    assert same_fold(c, full, "F2022H2")                              # its window closed before that bar
    assert rec(c, "F2023H1")["fitted"] == rec(full, "F2023H1")["fitted"]            # trained before it ...
    assert rec(c, "F2023H1")["forecast_sha256"] != rec(full, "F2023H1")["forecast_sha256"]   # ... forecast with it
    assert rec(c, "F2023H2")["train"]["matrix_sha256"] != rec(full, "F2023H2")["train"]["matrix_sha256"]
    assert rec(c, "F2023H2")["fitted"] != rec(full, "F2023H2")["fitted"]
    fc, ff = FF.forecast_frame(c), FF.forecast_frame(full)
    untouched = np.asarray(ff.index.get_level_values("decision_time") <= utc("2023-03-01"))
    assert fc[untouched].equals(ff[untouched]) and not fc[~untouched].equals(ff[~untouched])
    refused("INPUT_MISMATCH", FF.replay, full, bars(changed))


# ------------------------------------------------------------------------- identities and provenance
def test_inputs_versions_and_specification_are_recorded_and_pinned():
    a, b = base(), bars(base_raw())
    inp = a["inputs"]
    want = {s: x.sha256 for s, x in b.items()}
    assert inp["feature_inputs"] == want == inp["label_inputs"] and inp["reference"] == "BTCUSDT"
    assert inp["market_feature_symbols"] == sorted(b)                 # breadth and the reference read every symbol
    assert inp["data_last_close"] == "2024-06-19T00:00:00+00:00"
    for r in a["folds"]:
        pit = r["inputs_closed_before_test_end"]
        assert set(pit) == set(b) and pit == FF.inputs_closed_before(b, r["test_end"])
    early = FF.inputs_closed_before(b, "2022-09-02")                  # XRP's first bar closes on 2 September
    assert early["XRPUSDT"] is None and early["BTCUSDT"] and FF.inputs_closed_before(b, "2022-09-03")["XRPUSDT"]
    assert FF.inputs_closed_before(b, "2030-01-01") != want           # another fingerprint than the contract's
    sw = a["software"]
    assert sw["numpy"] == np.__version__ and sw["pandas"] == pd.__version__ and len(sw["fold_forecast_sha256"]) == 64
    assert set(sw) == {"python", "numpy", "pandas", "scikit_learn", "fold_forecast_sha256", "feature_contract_sha256"}
    spec = a["spec"]
    assert spec["contract"] == FC.CONTRACT_VERSION == "of2.i2.feature_label_contract.v1"
    assert spec["feature_set_sha256"] == FC.feature_set_sha256() and spec["label_spec_sha256"] == FC.label_spec_sha256()
    assert spec["embargo"] == "5 days 00:00:00" and spec["min_train_rows"] == 50 and spec["interval"] == FF.DAILY
    assert [m["model_id"] for m in spec["models"]] == ["ridge_fwd_ret", "logit_y_up"]
    assert [m["output"] for m in spec["models"]] == ["predicted_target", "raw_probability_uncalibrated"]
    assert a["spec_sha256"] == FF._sha(FF._canonical(spec))
    # the specification identity follows the plan, the models and the features, and not the data
    other_data = forecast({"BTCUSDT": walk(31), "ETHUSDT": walk(32), "XRPUSDT": walk(33)})
    assert other_data["spec_sha256"] == a["spec_sha256"] and other_data["values_sha256"] != a["values_sha256"]
    raw = base_raw()
    shifted = [PLAN[0], PLAN[1], PLAN[2], ("F2024", "2024-01-01", "2024-06-01")]
    ridge_only = FF.DEFAULT_MODELS[:1]
    v2 = (FF.ModelDef("ridge_fwd_ret", 2, "regression", "fwd_ret", FF.make_ridge),) + FF.DEFAULT_MODELS[1:]
    shas = {a["spec_sha256"], forecast(raw, shifted)["spec_sha256"], forecast(raw, models=ridge_only)["spec_sha256"],
            forecast(raw, models=v2)["spec_sha256"], forecast(raw, defs=FC.DEFAULT_FEATURES[:-1])["spec_sha256"]}
    assert len(shas) == 5
    # symbol-only features record no market inputs; each symbol still records its own bars
    solo = forecast(raw, defs=SYMBOL_DEFS)
    assert solo["inputs"]["market_feature_symbols"] == [] and solo["inputs"]["feature_inputs"] == want
    # replay under another model or feature set is refused before any comparison of values
    refused("SPEC_MISMATCH", FF.replay, a, b, models=v2)
    refused("SPEC_MISMATCH", FF.replay, a, b, defs=FC.DEFAULT_FEATURES[:-1])
    assert FF.replay(a, b)["reproduced"] is True


def test_runs_are_refused_without_a_synthetic_role_or_with_nonconforming_inputs():
    raw = base_raw()
    b = bars(raw)
    for role in (None, "REAL", "EXPLORATION", "CONFIRMATORY", "synthetic", ""):
        e = refused("DATA_ROLE_NOT_AUTHORISED", FF.run, b, PLAN, data_role=role)
        assert "synthetic bars only" in e.detail
    refused("DATA_ROLE_NOT_AUTHORISED", FF.run, b, PLAN)              # the role must be stated
    refused("FOLD_OVERLAP", FF.run, b, [PLAN[1], ("x", "2023-06-30", "2023-08-01")], data_role="SYNTHETIC")
    refused("NOT_VALIDATED", FF.run, raw, PLAN, data_role="SYNTHETIC")
    refused("NO_REFERENCE", FF.run, {"ETHUSDT": b["ETHUSDT"]}, PLAN, data_role="SYNTHETIC")
    twice = pd.concat([raw["BTCUSDT"], raw["BTCUSDT"].iloc[[100]]], ignore_index=True)
    refused("DUPLICATE_BAR", FC.validate_bars, "BTCUSDT", twice)      # a duplicate key never reaches a fold
    h4 = walk(1, n=60)
    h4["timestamp"] = pd.date_range("2023-01-01", periods=60, freq="4h", tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    refused("INTERVAL_NOT_SUPPORTED", FF.run, {"BTCUSDT": FC.validate_bars("BTCUSDT", h4, "4h")},
            [("f", "2023-01-05", "2023-01-08")], defs=SYMBOL_DEFS, data_role="SYNTHETIC")
    m = FF.DEFAULT_MODELS
    for models, code in [((), "NO_MODELS"), (m + m[:1], "DUPLICATE_MODEL"),
                         ((FF.ModelDef("x", 1, "ranking", "fwd_ret", FF.make_ridge),), "BAD_MODEL"),
                         ((FF.ModelDef("x", 1, "regression", "y_vol", FF.make_ridge),), "BAD_MODEL"),
                         ((FF.ModelDef("x", 1, "classification", "fwd_ret", FF.make_logit),), "BAD_MODEL")]:
        refused(code, FF.run, b, PLAN, models=models, data_role="SYNTHETIC")


# ------------------------------------------------------------------------- the artifact
def test_the_artifact_round_trips_once_and_tampering_is_refused(tmp_path):
    a = base()
    assert FF.verify(a) == {"artifact": FF.ARTIFACT_VERSION, "sha256": a["sha256"], "spec_sha256": a["spec_sha256"],
                            "values_sha256": a["values_sha256"], "rows": len(a["forecasts"]["rows"]),
                            "forecasts": a["coverage"]["ridge_fwd_ret"]["forecasts"] * 2}
    path = str(tmp_path / "i3_forecasts.json")
    digest = FF.write(a, path)
    data = open(path, "rb").read()
    assert digest == FF._sha(data) and data == FF.to_bytes(a) and data.endswith(b"\n") and b"NaN" not in data
    back = FF.read(path)
    assert back == a and FF.forecast_frame(back).equals(FF.forecast_frame(a))      # every float, bit for bit
    refused("OUTPUT_EXISTS", FF.write, a, path)                       # never replaced
    assert open(path, "rb").read() == data
    with open(str(tmp_path / "spaced.json"), "wb") as f:
        f.write(data.replace(b'"artifact":', b'"artifact": ', 1))
    refused("ARTIFACT_INVALID", FF.read, str(tmp_path / "spaced.json"))
    with open(str(tmp_path / "cut.json"), "wb") as f:
        f.write(data[:len(data) // 2])
    refused("ARTIFACT_INVALID", FF.read, str(tmp_path / "cut.json"))

    def edit(fn, seal=True):
        bad = copy.deepcopy(a)
        fn(bad)
        return reseal(bad) if seal else bad

    rows = a["forecasts"]["rows"]
    i = next(n for n, r in enumerate(rows) if r[5] == FF.FORECAST and r[2] == "F2023H2")
    j = next(n for n, r in enumerate(rows) if r[2] == "F2022H2")
    cases = {
        "value changed, old seal": (edit(lambda x: x["forecasts"]["rows"][i].__setitem__(6, 0.5), seal=False),
                                    "ARTIFACT_INVALID"),
        "seal only": (edit(lambda x: x.__setitem__("sha256", "0" * 64), seal=False), "ARTIFACT_INVALID"),
        "duplicate key": (edit(lambda x: (x["forecasts"]["rows"].append(list(rows[i])),
                                          x["evaluation_labels"]["rows"].append(
                                              list(a["evaluation_labels"]["rows"][i])))), "DUPLICATE_KEY"),
        "published before its decision": (edit(lambda x: x["forecasts"]["rows"][i].__setitem__(
            9, "2020-01-01T00:00:00+00:00")), "ARTIFACT_INVALID"),
        "non-finite value": (edit(lambda x: x["forecasts"]["rows"][i].__setitem__(6, None)), "ARTIFACT_INVALID"),
        "a forecast in a refused fold": (edit(lambda x: x["forecasts"]["rows"][j].__setitem__(5, FF.FORECAST) or
                                              x["forecasts"]["rows"][j].__setitem__(6, 0.1) or
                                              x["forecasts"]["rows"][j].__setitem__(9, rows[j][4])),
                                         "ARTIFACT_INVALID"),
        "labels of other keys": (edit(lambda x: x["evaluation_labels"]["rows"].pop()), "ARTIFACT_INVALID"),
        "training up to the cut": (edit(lambda x: x["folds"][4]["train"].__setitem__(
            "latest_label_end", x["folds"][4]["embargo_cut"])), "ARTIFACT_INVALID"),
        "another embargo": (edit(lambda x: x["spec"].__setitem__("embargo", "1 days 00:00:00")), "ARTIFACT_INVALID"),
        "fitted parameters": (edit(lambda x: x["folds"][4]["fitted"]["coef"].__setitem__(0, 9.0)),
                              "ARTIFACT_INVALID"),
        "overlapping plan": (edit(lambda x: x["spec"]["plan"][2].__setitem__(
            "test_start", "2023-06-01T00:00:00+00:00")), "FOLD_OVERLAP"),
        "a fold record removed": (edit(lambda x: x["folds"].pop()), "ARTIFACT_INVALID"),
        "a section removed": (edit(lambda x: x.pop("evidence")), "ARTIFACT_INVALID"),
        "another format": (edit(lambda x: x.__setitem__("artifact", "of2.i3.fold_forecasts.v0")), "ARTIFACT_INVALID"),
    }
    assert a["folds"][4]["status"] == FF.FITTED
    for name, (bad, code) in cases.items():
        e = refused(code, FF.verify, bad)
        for fn in (FF.forecast_frame, FF.label_frame, FF.to_bytes):   # nothing downstream accepts it either
            assert refused(code, fn, bad).code == e.code, name
    # a row moved to a time outside its fold
    moved = copy.deepcopy(a)
    for table, col in ((moved["forecasts"]["rows"], 4), (moved["evaluation_labels"]["rows"], 2)):
        table[i][col] = "2024-02-01T12:00:00+00:00"
    moved["forecasts"]["rows"][i][9] = "2024-02-01T12:00:00+00:00"
    moved["forecasts"]["rows"].sort(key=lambda r: (r[0], r[4], r[3]))
    moved["evaluation_labels"]["rows"].sort(key=lambda r: (r[0], r[2], r[1]))
    e = refused("ARTIFACT_INVALID", FF.verify, reseal(moved))
    assert "outside fold F2023H2" in e.detail


# ------------------------------------------------------------------------- research-only boundary
def test_the_module_is_offline_research_code_used_by_nothing_else():
    path = os.path.join(ROOT, "research", "fold_forecast.py")
    src = open(path, encoding="utf-8").read()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {x.name.split(".")[0] for x in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert mods <= {"__future__", "hashlib", "inspect", "json", "math", "os", "platform", "sys", "dataclasses",
                    "typing", "numpy", "pandas", "sklearn", "feature_contract"}, mods
    for bad in ("requests", "urllib", "socket", "subprocess", "place_order", "API_SECRET", "allow_trading",
                "LIVE_TRADING_LOCKED", "os.environ", "to_csv", "to_parquet", "state/", "read_csv", "load_universe",
                "joblib", "pickle", "datetime.now", "time.time", "random"):
        assert bad not in src, bad
    assert re.findall(r"\bopen\(([^)]*)\)", src) == ['path, "xb"', 'path, "rb"']   # write once, read; nothing else
    users = []
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in (".git", ".venv", "venv", "__pycache__", "tests", "state", "data")]
        for fn in files:
            if fn.endswith(".py") and fn != "fold_forecast.py":
                text = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if re.search(r"^\s*(from|import)\s+(research\.)?fold_forecast\b", text, re.M):
                    users.append(os.path.relpath(os.path.join(d, fn), ROOT))
    assert users == []
