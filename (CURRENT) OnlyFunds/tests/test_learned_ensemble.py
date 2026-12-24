"""I4 learned combiner: source re-check, declared folds, purged training, fixed method, paired comparison, leakage.

Offline and synthetic only. Sources are I3 artifacts built by the tested I3 code on the seeded worlds of
``tests/test_fold_forecast.py``; the planted worlds replace forecasts and labels in such an artifact and re-seal it,
so a known structure can be checked. ``fold_forecast`` is imported here, by the tests, as the reference for the
source format; the module under test reads the artifact as data and does not import it.
"""
import ast
import copy
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fold_forecast as FF  # noqa: E402
import learned_ensemble as LE  # noqa: E402
import test_fold_forecast as T  # noqa: E402

DAY = pd.Timedelta(days=1)
PLAN = [("F2023H2", ["F2022H2", "F2023H1"]), ("F2024", ["F2022H2", "F2023H1", "F2023H2"])]
RIDGE, LOGIT = "ridge_fwd_ret", "logit_y_up"
FOLD_FIXED = ("status", "refusal", "fitted", "fitted_sha256", "values_sha256")
TRAIN_FIXED = ("keys_sha256", "matrix_sha256", "admitted", "latest_label_end")


def utc(s):
    return pd.Timestamp(s, tz="UTC")


def base():
    return T.base()                                   # the I3 artifact of three seeded random walks (shared: read only)


def edited(fn, source=None):
    """A re-sealed copy of an I3 artifact after ``fn`` changed it."""
    a = copy.deepcopy(source or base())
    fn(a)
    return T.reseal(a)


def planted(kind, seed=0):
    """An I3-format artifact whose forecasts and labels have a known structure.
    ``complementary``: the return forecast knows one half of the target, the probability the other half.
    ``one_informative``: the return forecast knows the target's signal, the probability is noise."""
    def plant(a):
        r = np.random.default_rng(seed)
        keys = sorted({(x[4], x[3]) for x in a["forecasts"]["rows"]})
        draw = {k: r.normal(size=4) for k in keys}
        both = kind == "complementary"
        for row in a["forecasts"]["rows"]:
            if row[5] == FF.FORECAST:
                s1, s2, _, noise = draw[(row[4], row[3])]
                row[6] = float(0.02 * s1) if row[0] == RIDGE else float(1 / (1 + math.exp(-1.5 * (s2 if both else noise))))
        for row in a["evaluation_labels"]["rows"]:
            if row[5] is not None:
                s1, s2, e, _ = draw[(row[2], row[1])]
                y = 0.02 * s1 + (0.02 * s2 if both else 0.0) + 0.03 * e
                row[5] = float(y) if row[0] == RIDGE else float(y > 0.005)
    return edited(plant)


def combine(source=None, plan=PLAN, **kw):
    return LE.run(source or base(), plan, data_role=LE.SYNTHETIC, **kw)


def rec(a, fold):
    return next(r for r in a["folds"] if r["evaluate"] == fold)


def same_fold(a, b, fold):
    ra, rb = rec(a, fold), rec(b, fold)
    return all(ra[k] == rb[k] for k in FOLD_FIXED) and all(ra["train"][k] == rb["train"][k] for k in TRAIN_FIXED)


def reseal4(a):
    cols, rows = a["forecasts"]["columns"], a["forecasts"]["rows"]
    a["spec_sha256"] = LE._sha(LE._canonical(a["spec"]))
    a["values_sha256"] = LE._values_sha(cols, rows)
    a["labels_sha256"] = LE._sha(LE._canonical(a["evaluation_labels"]["rows"]))
    a["comparison_sha256"] = LE._sha(LE._canonical(a["comparison"]))
    for r in a["folds"]:
        mine = [x for x in rows if x[0] == r["evaluate"]]
        r["values_sha256"] = LE._values_sha(cols, mine)
        r["test"]["rows"], r["test"]["combined"] = len(mine), sum(1 for x in mine if x[3] == LE.COMBINED)
        r["fitted_sha256"] = None if r["fitted"] is None else LE._sha(LE._canonical(r["fitted"]))
    a["coverage"] = LE._coverage(a["folds"])
    a["sha256"] = LE._sha(LE._canonical({k: v for k, v in a.items() if k != "sha256"}))
    return a


def refused(code, fn, *args, **kw):
    with pytest.raises(LE.EnsembleError) as e:
        fn(*args, **kw)
    assert e.value.code == code, (e.value.code, e.value.detail)
    return e.value


def frames(source):
    f, lab = FF.forecast_frame(source), FF.label_frame(source)
    return f.xs(RIDGE, level="model_id"), f.xs(LOGIT, level="model_id"), lab.xs(RIDGE, level="model_id")


def admitted(source, train_folds, test_start):
    """The training rows, recomputed here from the I3 tables alone."""
    fr, fl, lr = frames(source)
    cut = utc(test_start) - 5 * DAY
    ok = (fr.fold.isin(train_folds) & (fr.status == FF.FORECAST) & (fl.status == FF.FORECAST)
          & lr.label_value.notna() & (lr.label_end < cut))
    return fr.index[ok.to_numpy()], fr, fl, lr


# ------------------------------------------------------------------------- the source
def test_the_source_is_rechecked_as_data_and_its_fingerprints_are_carried_forward():
    src = base()
    assert LE.SOURCE_VERSION == FF.ARTIFACT_VERSION and LE.SOURCE_FORECAST_COLUMNS == FF.FORECAST_COLUMNS
    assert LE.SOURCE_VALUE_COLUMNS == FF.VALUE_COLUMNS and LE.SOURCE_LABEL_COLUMNS == FF.LABEL_COLUMNS
    assert LE.EMBARGO == str(FF.EMBARGO) == src["spec"]["embargo"] and LE.DAILY == FF.DAILY
    assert LE.SOURCE_EVIDENCE_CLASS == FF.EVIDENCE["class"] and LE.FORECAST == FF.FORECAST
    assert (LE.FITTED, LE.REFUSED) == (FF.FITTED, FF.REFUSED)
    assert LE._source_values_sha(src["forecasts"]["rows"]) == FF._values_sha(src["forecasts"]["rows"])
    assert LE._canonical(src) == FF._canonical(src)
    info = LE.check_source(src)
    for k in ("sha256", "spec_sha256", "values_sha256", "labels_sha256"):
        assert info[k] == src[k]
    assert info["feature_set_sha256"] == src["spec"]["feature_set_sha256"] == T.FC.feature_set_sha256()
    assert info["label_spec_sha256"] == src["spec"]["label_spec_sha256"] and info["contract"] == T.FC.CONTRACT_VERSION
    assert info["models"] == {m["model_id"]: LE._sha(LE._canonical(m)) for m in src["spec"]["models"]}
    assert info["model_targets"] == {LOGIT: "y_up", RIDGE: "fwd_ret"} and info["plan"] == src["spec"]["plan"]
    assert info["folds"]["F2024/" + RIDGE] == {"status": "FITTED", "refusal": None, "forecast_sha256": next(
        r["forecast_sha256"] for r in src["folds"] if (r["fold"], r["model_id"]) == ("F2024", RIDGE))}
    assert info["folds"]["F2022H2/" + LOGIT]["refusal"] == "INSUFFICIENT_TRAINING" and len(info["folds"]) == 8
    assert info["feature_inputs"] == src["inputs"]["feature_inputs"]
    a = combine()
    assert a["source"] == info and a["spec"]["source_spec_sha256"] == src["spec_sha256"]
    assert json.loads(json.dumps(src)) == src and LE.check_source(json.loads(json.dumps(src))) == info


def test_this_check_and_the_i3_verifier_refuse_the_same_altered_sources():
    src = base()
    rows = src["forecasts"]["rows"]
    i = next(n for n, r in enumerate(rows) if r[5] == FF.FORECAST and r[2] == "F2023H2")
    j = next(n for n, r in enumerate(rows) if r[2] == "F2022H2")

    def raw(fn):
        a = copy.deepcopy(src)
        fn(a)
        return a

    def forecast_in_refused_fold(x):
        x["forecasts"]["rows"][j][5:7] = [FF.FORECAST, 0.1]
        x["forecasts"]["rows"][j][9] = rows[j][4]

    def moved(x):
        for table, col in ((x["forecasts"]["rows"], 4), (x["evaluation_labels"]["rows"], 2)):
            table[i][col] = "2024-02-01T12:00:00+00:00"
        x["forecasts"]["rows"][i][9] = "2024-02-01T12:00:00+00:00"
        x["forecasts"]["rows"].sort(key=lambda r: (r[0], r[4], r[3]))
        x["evaluation_labels"]["rows"].sort(key=lambda r: (r[0], r[2], r[1]))

    cases = {
        "value changed, old seal": (raw(lambda x: x["forecasts"]["rows"][i].__setitem__(6, 0.5)), "SOURCE_INVALID"),
        "label changed, old seal": (raw(lambda x: x["evaluation_labels"]["rows"][i].__setitem__(5, 9.0)),
                                    "SOURCE_INVALID"),
        "seal only": (raw(lambda x: x.__setitem__("sha256", "0" * 64)), "SOURCE_INVALID"),
        "duplicate key": (edited(lambda x: (x["forecasts"]["rows"].append(list(rows[i])),
                                            x["evaluation_labels"]["rows"].append(
                                                list(src["evaluation_labels"]["rows"][i])))), "DUPLICATE_KEY"),
        "row outside its fold": (edited(moved), "SOURCE_INVALID"),
        "published before its decision": (edited(lambda x: x["forecasts"]["rows"][i].__setitem__(
            9, "2020-01-01T00:00:00+00:00")), "SOURCE_INVALID"),
        "non-finite value": (edited(lambda x: x["forecasts"]["rows"][i].__setitem__(6, None)), "SOURCE_INVALID"),
        "a forecast in a refused fold": (edited(forecast_in_refused_fold), "SOURCE_INVALID"),
        "labels of other keys": (edited(lambda x: x["evaluation_labels"]["rows"].pop()), "SOURCE_INVALID"),
        "overlapping plan": (edited(lambda x: x["spec"]["plan"][2].__setitem__(
            "test_start", "2023-06-01T00:00:00+00:00")), "SOURCE_INVALID"),
        "a fold record removed": (edited(lambda x: x["folds"].pop()), "SOURCE_INVALID"),
        "eligible forward observation": (edited(lambda x: x["evidence"].__setitem__(
            "eligible_forward_observation", True)), "SOURCE_NOT_SYNTHETIC"),
        "another data role": (edited(lambda x: x["evidence"].__setitem__("data_role", "EXPLORATION")),
                              "SOURCE_NOT_SYNTHETIC"),
        "grants a fill": (edited(lambda x: x["execution"].__setitem__("grants_simulated_fill", True)),
                          "SOURCE_INVALID"),
        "another format": (edited(lambda x: x.__setitem__("artifact", "of2.i3.fold_forecasts.v0")),
                           "SOURCE_INCOMPATIBLE"),
    }
    for name, (bad, code) in cases.items():
        with pytest.raises(T.FC.ContractError):                       # the I3 code refuses it ...
            FF.verify(bad)
            raise AssertionError(f"the I3 verifier accepted: {name}")
        refused(code, LE.check_source, bad)                           # ... and so does this consumer
        refused(code, LE.run, bad, PLAN, data_role=LE.SYNTHETIC)      # before anything is combined
    for good in (src, planted("complementary"), planted("one_informative")):
        FF.verify(good)
        LE.check_source(good)
    # stricter here: this consumer carries the input fingerprints forward, so a source without them is refused
    without_inputs = edited(lambda x: x.pop("inputs"))
    FF.verify(without_inputs)
    refused("SOURCE_INVALID", LE.check_source, without_inputs)


def test_incompatible_sources_roles_and_configurations_are_refused():
    src = base()
    for role in (None, "REAL", "EXPLORATION", "CONFIRMATORY", "synthetic", ""):
        assert "synthetic forecasts only" in refused("DATA_ROLE_NOT_AUTHORISED", LE.run, src, PLAN,
                                                     data_role=role).detail
    refused("DATA_ROLE_NOT_AUTHORISED", LE.run, src, PLAN)             # the role must be stated
    for not_i3 in ({}, [], None, "artifact", {"artifact": "something else"}, combine()):
        refused("SOURCE_INCOMPATIBLE", LE.check_source, not_i3)        # an I4 artifact is not a source either
    refused("SOURCE_INCOMPATIBLE", combine, edited(lambda x: x["spec"].__setitem__("embargo", "1 days 00:00:00")))
    refused("SOURCE_INCOMPATIBLE", combine, edited(lambda x: x["spec"].__setitem__("interval", "0 days 04:00:00")))
    refused("SOURCE_INCOMPATIBLE", combine, edited(lambda x: x["forecasts"].__setitem__(
        "columns", list(FF.FORECAST_COLUMNS) + ["extra"])))

    def one_model_short(x):                                            # the two models no longer cover the same rows
        n = next(k for k, r in enumerate(x["forecasts"]["rows"]) if r[0] == LOGIT and r[2] == "F2024")
        del x["forecasts"]["rows"][n], x["evaluation_labels"]["rows"][n]
    refused("SOURCE_INCOMPATIBLE", combine, edited(one_model_short))
    refused("UNKNOWN_CONSTITUENT", combine, constituents=(RIDGE, "gbm_y_up"))
    refused("BAD_CONSTITUENTS", combine, constituents=(RIDGE,))
    refused("BAD_CONSTITUENTS", combine, constituents=(RIDGE, RIDGE))
    refused("BAD_TARGET", combine, target_model="gbm_y_up")
    for weights in ({RIDGE: 1.0}, {RIDGE: 0.7, LOGIT: 0.7}, {RIDGE: 1.5, LOGIT: -0.5}, {RIDGE: 0.5, "x": 0.5},
                    {RIDGE: float("nan"), LOGIT: 0.5}):
        refused("BAD_STATIC_WEIGHTS", combine, static_weights=weights)
    assert combine(static_weights={RIDGE: 0.25, LOGIT: 0.75})["spec"]["static_weights"] == {RIDGE: 0.25, LOGIT: 0.75}


# ------------------------------------------------------------------------- declared folds
def test_the_plan_declares_chronological_folds_and_refuses_any_overlap():
    sp = base()["spec"]["plan"]
    plan = LE.ensemble_plan(PLAN, sp)
    assert plan == [{"evaluate": "F2023H2", "train": ["F2022H2", "F2023H1"]},
                    {"evaluate": "F2024", "train": ["F2022H2", "F2023H1", "F2023H2"]}]
    assert LE.ensemble_plan(plan, sp) == plan                          # the mapping form, as stored
    assert LE.ensemble_plan([("F2024", ["F2023H2", "F2022H2"])], sp)[0]["train"] == ["F2022H2", "F2023H2"]
    for bad, code in [
        ([("F2023H2", ["F2023H2"])], "TRAIN_FOLD_NOT_EARLIER"),         # learning from the fold being evaluated
        ([("F2023H2", ["F2023H1", "F2024"])], "TRAIN_FOLD_NOT_EARLIER"),  # learning from a later fold
        ([("F2023H1", ["F2023H2"])], "TRAIN_FOLD_NOT_EARLIER"),
        ([("F2024", ["F2023H1"]), ("F2023H2", ["F2023H1"])], "EVAL_ORDER"),
        ([("F2024", ["F2023H1"]), ("F2024", ["F2023H2"])], "DUPLICATE_EVAL_FOLD"),
        ([("F2024", ["F2023H1", "F2023H1"])], "DUPLICATE_TRAIN_FOLD"),
        ([("F2024", [])], "NO_TRAIN_FOLDS"), ([("F2022H2", [])], "NO_TRAIN_FOLDS"),
        ([("F2025", ["F2023H1"])], "UNKNOWN_FOLD"), ([("F2024", ["F2021"])], "UNKNOWN_FOLD"),
        ([("F2024", "F2023H1")], "BAD_PLAN"), ([("F2024",)], "BAD_PLAN"), (["F2024"], "BAD_PLAN"),
        ([(2024, ["F2023H1"])], "BAD_PLAN"), ([], "NO_FOLDS"),
    ]:
        refused(code, LE.ensemble_plan, bad, sp)
        refused(code, combine, plan=bad)
    # a source fold that overlapped another would be refused with the source; folds that only touch are disjoint
    touching = [{"name": "a", "test_start": "2024-01-01", "test_end": "2024-02-01"},
                {"name": "b", "test_start": "2024-02-01", "test_end": "2024-03-01"}]
    assert LE.ensemble_plan([("b", ["a"])], touching) == [{"evaluate": "b", "train": ["a"]}]
    overlapping = [touching[0], {"name": "b", "test_start": "2024-01-31", "test_end": "2024-03-01"}]
    refused("TRAIN_FOLD_NOT_EARLIER", LE.ensemble_plan, [("b", ["a"])], overlapping)


# ------------------------------------------------------------------------- training rows
def test_training_rows_are_from_earlier_folds_and_strictly_before_the_cutoff():
    src, a = base(), combine()
    earlier = None
    for fold, train_folds in PLAN:
        r = rec(a, fold)
        start = utc(r["test_start"])
        cut = start - 5 * DAY
        want, fr, fl, lr = admitted(src, train_folds, r["test_start"])
        tr = r["train"]
        assert r["training_cutoff"] == cut.isoformat() and tr["folds"] == train_folds
        assert tr["admitted"] == len(want) and tr["keys_sha256"] == LE._sha(
            LE._canonical([[t.isoformat(), s] for t, s in want]))
        # every admitted row is an out-of-fold forecast of an earlier fold, decided before this fold
        assert set(fr.fold[want]) <= set(train_folds) and (want.get_level_values("decision_time") < start).all()
        assert (lr.label_end[want] < cut).all()
        # daily bars, 20-bar horizon: the last admitted decision is 26 days before the fold, its label ends the
        # day before the cutoff. A label ending exactly on the cutoff is known, but not strictly before it
        assert utc(tr["latest_label_end"]) == cut - DAY == lr.label_end[want].max()
        assert utc(tr["last_decision"]) == start - 26 * DAY
        on_cut = (start - 25 * DAY, "BTCUSDT")
        assert lr.label_end[on_cut] == cut and on_cut not in want and (start - 26 * DAY, "BTCUSDT") in want
        assert tr["candidates"] == int(fr.fold.isin(train_folds).sum()) == tr["admitted"] + sum(tr["omitted"].values())
        assert tr["omitted"][LE.NOT_BEFORE_CUTOFF] == 25 * (2 if fold == "F2023H2" else 3)   # ETH has no forecasts then
        assert tr["omitted"][f"{LE.CONSTITUENT_MISSING}:{RIDGE}:FOLD_REFUSED:INSUFFICIENT_TRAINING"] == 488
        if earlier is not None:
            assert set(earlier) < set(want)                            # expanding
        earlier = want
    assert rec(a, "F2023H2")["train"]["admitted"] == 234 and rec(a, "F2024")["train"]["admitted"] == 753


def test_a_label_ending_exactly_on_the_cutoff_is_excluded_and_one_instant_earlier_is_admitted():
    src, a = base(), combine()
    key = ("2023-06-06T00:00:00+00:00", "BTCUSDT")                    # decided 25 days before F2023H2
    lab = next(r for r in src["evaluation_labels"]["rows"] if r[0] == RIDGE and (r[2], r[1]) == key)
    assert lab[4] == rec(a, "F2023H2")["training_cutoff"] == "2023-06-26T00:00:00+00:00"

    def end_at(when):
        def fn(x):
            for r in x["evaluation_labels"]["rows"]:
                if (r[2], r[1]) == key:
                    r[4] = when
        return fn
    earlier = combine(edited(end_at("2023-06-25T23:59:59.999999+00:00")))
    assert rec(earlier, "F2023H2")["train"]["admitted"] == 235
    assert rec(earlier, "F2023H2")["train"]["omitted"][LE.NOT_BEFORE_CUTOFF] == 49
    assert rec(earlier, "F2023H2")["fitted"] != rec(a, "F2023H2")["fitted"]
    for same_or_later in ("2023-06-26T00:00:00+00:00", "2023-06-26T00:00:00.000001+00:00", "2023-07-15T00:00:00+00:00"):
        b = combine(edited(end_at(same_or_later)))
        assert same_fold(a, b, "F2023H2") and rec(b, "F2023H2")["train"]["admitted"] == 234


# ------------------------------------------------------------------------- the method
def test_the_combiner_is_the_declared_ridge_on_fold_standardised_forecasts():
    from sklearn.linear_model import Ridge
    src, a = base(), combine()
    spec = a["spec"]
    assert (spec["method"], spec["target"], spec["loss"], spec["output"]) == (
        LE.METHOD, "fwd_ret", "squared_error", "predicted_fwd_ret")
    assert spec["constituents"] == [RIDGE, LOGIT] and spec["target_model"] == RIDGE
    assert spec["unit_transforms"] == {RIDGE: "identity", LOGIT: "fold_fitted_line"}
    assert spec["static_weights"] == {RIDGE: 0.5, LOGIT: 0.5} and spec["ridge_alpha"] == 1.0 == LE.RIDGE_ALPHA
    assert spec["arms"] == ["learned", "constituent:" + RIDGE, "constituent:" + LOGIT, "static", "train_mean"]
    assert spec["min_train_rows"] == 50 and spec["embargo"] == "5 days 00:00:00"
    out = LE.forecast_frame(a)
    for fold, train_folds in PLAN:
        r = rec(a, fold)
        want, fr, fl, lr = admitted(src, train_folds, r["test_start"])
        x = np.column_stack([fr.forecast[want], fl.forecast[want]])
        y = lr.label_value[want].to_numpy()
        fit = r["fitted"]
        assert np.allclose(fit["means"], x.mean(axis=0), rtol=0, atol=1e-14)
        assert np.allclose(fit["sds"], x.std(axis=0), rtol=0, atol=1e-14)              # of the training rows only
        assert fit["target_mean"] == pytest.approx(y.mean(), abs=1e-15)
        ref = Ridge(alpha=1.0).fit((x - x.mean(axis=0)) / x.std(axis=0), y)
        assert np.allclose(fit["weights"], ref.coef_, rtol=0, atol=1e-12) and ref.intercept_ == pytest.approx(y.mean())
        slope, intercept = np.polyfit(x[:, 1], y, 1)
        assert fit["unit_transforms"][0] == {"kind": "identity", "intercept": 0.0, "slope": 1.0}
        assert fit["unit_transforms"][1]["kind"] == "fold_fitted_line"
        assert fit["unit_transforms"][1]["slope"] == pytest.approx(slope, abs=1e-12)
        assert fit["unit_transforms"][1]["intercept"] == pytest.approx(intercept, abs=1e-12)
        mine = out[(out.fold == fold) & (out.status == LE.COMBINED)]
        f1, f2 = fr.forecast[mine.index].to_numpy(), fl.forecast[mine.index].to_numpy()
        z = (np.column_stack([f1, f2]) - x.mean(axis=0)) / x.std(axis=0)
        assert np.allclose(mine.learned, ref.predict(z), rtol=0, atol=1e-12)
        assert np.array_equal(mine["constituent:" + RIDGE].to_numpy(), f1)              # already in target units
        assert np.allclose(mine["constituent:" + LOGIT], intercept + slope * f2, rtol=0, atol=1e-12)
        assert np.allclose(mine.static, 0.5 * f1 + 0.5 * (intercept + slope * f2), rtol=0, atol=1e-12)
        assert (mine.train_mean == fit["target_mean"]).all()
    # a forecast depends on its own row only
    fit = rec(a, "F2024")["fitted"]
    one = LE.predict_row(fit, [0.01, 0.6], [0.5, 0.5])
    assert one == LE.predict_row(fit, [0.01, 0.6], [0.5, 0.5]) and set(one) == {"learned", "constituents", "static",
                                                                              "train_mean"}


def test_refused_folds_missing_constituents_and_degenerate_training_have_stable_reasons(monkeypatch):
    # every training fold was refused upstream: nothing to learn from
    a = combine(plan=[("F2023H1", ["F2022H2"])])
    r = rec(a, "F2023H1")
    assert (r["status"], r["refusal"], r["fitted"], r["fitted_sha256"]) == (LE.REFUSED, LE.INSUFFICIENT_TRAINING,
                                                                           None, None)
    assert r["train"]["admitted"] == 0 and r["train"]["latest_label_end"] is None
    assert r["train"]["omitted"] == {f"{LE.CONSTITUENT_MISSING}:{RIDGE}:FOLD_REFUSED:INSUFFICIENT_TRAINING": 488}
    assert r["test"] == {"rows": 543, "combined": 0, "omitted": {f"{LE.FOLD_REFUSED}:{LE.INSUFFICIENT_TRAINING}": 543}}
    assert a["coverage"]["folds_refused"] == {LE.INSUFFICIENT_TRAINING: 1} and r["comparison"]["rows"] == 0
    f = LE.forecast_frame(a)
    assert f.learned.isna().all() and f.combined_available_at.isna().all()          # never a default forecast
    LE.verify(a)
    # one constituent missing on a held-out row: no combined forecast for that row, the others are unaffected
    full = combine()
    r = rec(full, "F2023H2")
    assert r["test"] == {"rows": 552, "combined": 544,
                         "omitted": {f"{LE.CONSTITUENT_MISSING}:{RIDGE}:FEATURE_INCOMPLETE": 8}}
    f = LE.forecast_frame(full)
    gap = f[f.status != LE.COMBINED]
    assert len(gap) == 8 and gap[full["spec"]["arms"]].isna().all().all()

    # one model refused in the training fold (as a one-class classifier is): its rows cannot be learned from
    def logit_refused(x):
        for row in x["forecasts"]["rows"]:
            if row[0] == LOGIT and row[2] == "F2023H1":
                row[5], row[6], row[9] = "FOLD_REFUSED:ONE_CLASS", None, None
        for fr in x["folds"]:
            if (fr["fold"], fr["model_id"]) == ("F2023H1", LOGIT):
                fr.update(status="REFUSED", refusal="ONE_CLASS", fitted=None, transform_sha256=None, model_sha256=None)
    src = edited(logit_refused)
    FF.verify(src)
    b = combine(src)
    assert rec(b, "F2023H2")["refusal"] == LE.INSUFFICIENT_TRAINING
    assert rec(b, "F2023H2")["train"]["omitted"][f"{LE.CONSTITUENT_MISSING}:{LOGIT}:FOLD_REFUSED:ONE_CLASS"] == 284
    assert rec(b, "F2024")["status"] == LE.FITTED                      # it learns from F2023H2 alone
    assert rec(b, "F2024")["train"]["admitted"] == 753 - 284         # without the 284 rows of F2023H1

    # the row limit: exactly enough rows fit, one fewer does not
    monkeypatch.setattr(LE, "MIN_TRAIN_ROWS", 234)
    assert rec(combine(), "F2023H2")["status"] == LE.FITTED
    monkeypatch.setattr(LE, "MIN_TRAIN_ROWS", 235)
    limited = combine()
    assert (rec(limited, "F2023H2")["refusal"], rec(limited, "F2024")["status"]) == (LE.INSUFFICIENT_TRAINING, LE.FITTED)
    assert limited["spec"]["min_train_rows"] == 235 and limited["spec_sha256"] != full["spec_sha256"]
    monkeypatch.undo()

    # a constituent, or the target, without variation in the training rows
    def flat_forecast(x):
        for row in x["forecasts"]["rows"]:
            if row[0] == LOGIT and row[5] == FF.FORECAST and row[2] == "F2023H1":
                row[6] = 0.5

    def flat_target(x):
        for row in x["evaluation_labels"]["rows"]:
            if row[0] == RIDGE and row[5] is not None and row[2] < "2023-07-01":
                row[5] = 0.01
    flat = combine(edited(flat_forecast), plan=PLAN[:1])
    assert (rec(flat, "F2023H2")["status"], rec(flat, "F2023H2")["refusal"]) == (LE.REFUSED, LE.DEGENERATE_CONSTITUENT)
    assert rec(flat, "F2023H2")["train"]["admitted"] == 234 and rec(flat, "F2023H2")["test"]["combined"] == 0
    still = combine(edited(flat_target), plan=PLAN[:1])
    assert rec(still, "F2023H2")["refusal"] == LE.DEGENERATE_TARGET
    for x in (flat, still, limited, b):
        LE.verify(x)


# ------------------------------------------------------------------------- comparison and coverage
def test_every_arm_is_compared_on_the_same_held_out_rows_with_paired_differences():
    src, a = base(), combine()
    out = LE.forecast_frame(a)
    arms = a["spec"]["arms"]
    _, _, lr = frames(src)
    pooled_d = {arm: [] for arm in arms[1:]}
    for fold, _ in PLAN:
        r = rec(a, fold)
        c = r["comparison"]
        mine = out[(out.fold == fold) & (out.status == LE.COMBINED)]
        y = lr.label_value[mine.index]
        m = mine[y.notna().to_numpy()]                                 # matured labels only; the same rows for all
        y = y[m.index].to_numpy()
        assert c["rows"] == len(m) == r["label_coverage"]["combined_with_label"]
        assert not m[arms].isna().any().any()
        loss = {arm: (m[arm].to_numpy() - y) ** 2 for arm in arms}
        dates = sorted(set(m.index.get_level_values("decision_time")))
        assert c["dates"] == len(dates) and c["blocks"] == math.ceil(len(dates) / 21) and c["block_dates"] == 21
        for arm in arms:
            assert c["mean_squared_error"][arm] == pytest.approx(loss[arm].mean(), rel=1e-12)
        for arm in arms[1:]:
            d = loss["learned"] - loss[arm]
            pooled_d[arm] += list(d)
            got = c["learned_minus"][arm]
            assert got["mean_difference"] == pytest.approx(d.mean(), rel=1e-9, abs=1e-18)
            assert got["mean_difference"] == pytest.approx(
                c["mean_squared_error"]["learned"] - c["mean_squared_error"][arm], rel=1e-9, abs=1e-18)
            assert got["median_difference"] == pytest.approx(float(np.median(d)), abs=1e-18)
            assert got["share_of_rows_learned_lower"] == pytest.approx((d < 0).mean())
            block = pd.Series(d).groupby([dates.index(t) // 21 for t in m.index.get_level_values("decision_time")]).mean()
            assert np.allclose(got["block_mean_differences"], block.to_numpy(), rtol=1e-9, atol=1e-18)
            assert got["blocks_learned_lower"] + got["blocks_learned_higher"] <= c["blocks"] == len(block)
    pooled = a["comparison"]["pooled"]
    assert pooled["rows"] == 994 == a["coverage"]["combined_with_label"]
    for arm in arms[1:]:
        assert pooled["learned_minus"][arm]["mean_difference"] == pytest.approx(np.mean(pooled_d[arm]), rel=1e-9)
    assert a["comparison"]["folds"] == {f: rec(a, f)["comparison"] for f, _ in PLAN}
    # coverage is reported apart from the comparison; unmatured rows are combined but not compared
    cov = a["coverage"]
    assert cov == {"folds": 2, "folds_refused": {}, "test_rows": 1065, "combined": 1057,
                   "omitted": {f"{LE.CONSTITUENT_MISSING}:{RIDGE}:FEATURE_INCOMPLETE": 8},
                   "combined_with_label": 994, "combined_without_label": {"INSUFFICIENT_FUTURE": 63}}
    unmatured = out[(out.fold == "F2024") & (out.status == LE.COMBINED)].index.difference(
        lr.index[lr.label_value.notna().to_numpy()])
    assert len(unmatured) == 63 and out.learned[unmatured].notna().all()
    labels = pd.DataFrame(a["evaluation_labels"]["rows"], columns=a["evaluation_labels"]["columns"])
    assert len(labels) == len(out) and labels.label_value.isna().sum() == 63


def test_a_planted_world_where_learning_the_combination_beats_every_fixed_alternative():
    src = planted("complementary")
    a = combine(src)
    LE.verify(a)
    for fold, _ in PLAN:
        r = rec(a, fold)
        mse, diff = r["comparison"]["mean_squared_error"], r["comparison"]["learned_minus"]
        assert r["status"] == LE.FITTED and all(w > 0 for w in r["fitted"]["weights"])    # it uses both forecasts
        assert mse["learned"] < 0.95 * mse["static"] < mse["train_mean"]
        assert mse["learned"] < 0.85 * min(mse["constituent:" + RIDGE], mse["constituent:" + LOGIT])
        assert 0.00085 < mse["learned"] < 0.00110                      # close to the planted noise, 0.03 squared
        for arm in ("static", "constituent:" + RIDGE, "constituent:" + LOGIT, "train_mean"):
            assert diff[arm]["mean_difference"] < 0 and diff[arm]["blocks_learned_lower"] > diff[arm]["blocks_learned_higher"]
    pooled = a["comparison"]["pooled"]
    assert pooled["learned_minus"]["static"]["blocks_learned_lower"] >= 15
    # one informative forecast and one of noise: the fixed half-and-half mix is diluted, the learned weights are not
    one = combine(planted("one_informative"))
    for fold, _ in PLAN:
        r = rec(one, fold)
        w = r["fitted"]["weights"]
        mse = r["comparison"]["mean_squared_error"]
        assert abs(w[1]) < 0.15 * w[0] and mse["learned"] < 0.95 * mse["static"]
        # about as good as the informative forecast alone (that one is exactly calibrated here; the learned
        # weights carry estimation error, so they cannot beat it)
        assert mse["constituent:" + RIDGE] < mse["learned"] < 1.06 * mse["constituent:" + RIDGE]
    # these are generated forecasts: the artifact says so and claims nothing
    for x in (a, one):
        assert x["evidence"]["class"] == "SYNTHETIC_RESEARCH_ONLY" and x["evidence"]["claims"] == "NONE AUTHORISED"
        assert x["evidence"]["eligible_forward_observation"] is False


def test_a_no_skill_world_gives_no_edge_and_no_claim():
    a = combine()                                                      # I3 forecasts of seeded random walks
    pooled = a["comparison"]["pooled"]
    mse = pooled["mean_squared_error"]
    assert mse["learned"] > mse["train_mean"] and mse["static"] > mse["train_mean"]    # nobody beats no forecast
    assert pooled["learned_minus"]["train_mean"]["mean_difference"] > 0
    for fold, _ in PLAN:
        c = rec(a, fold)["comparison"]
        assert c["mean_squared_error"]["learned"] > c["mean_squared_error"]["train_mean"]
    assert a["evidence"]["claims"] == "NONE AUTHORISED" and "no claim is made" in a["comparison"]["note"]
    text = json.dumps(a["comparison"]).lower() + json.dumps(a["evidence"]).lower()
    for word in ("p_value", "p-value", "significant", "pass", "confidence", "outperform"):
        assert word not in text, word


# ------------------------------------------------------------------------- leakage
def test_future_labels_cannot_change_a_fold_and_an_eligible_label_does():
    src, a = base(), combine()
    cut = rec(a, "F2023H2")["training_cutoff"]

    def later_labels(x):                                               # every label not known before the cutoff
        for r in x["evaluation_labels"]["rows"]:
            if r[5] is not None and r[4] >= cut:
                r[5] = float(r[5] + 0.25) if r[0] == RIDGE else float(1 - r[5])
    b = combine(edited(later_labels))
    assert b["source"]["labels_sha256"] != a["source"]["labels_sha256"]
    assert same_fold(a, b, "F2023H2") and rec(a, "F2023H2")["train"] == rec(b, "F2023H2")["train"]
    assert rec(a, "F2023H2")["comparison"] != rec(b, "F2023H2")["comparison"]          # its held-out labels moved
    assert not same_fold(a, b, "F2024")                                # control: the next fold learns from them
    fa, fb = LE.forecast_frame(a), LE.forecast_frame(b)
    early = (fa.fold == "F2023H2").to_numpy()
    assert fb[early].equals(fa[early]) and not fb[~early].equals(fa[~early])

    def one_eligible_label(x):
        r = next(r for r in x["evaluation_labels"]["rows"] if r[0] == RIDGE and r[5] is not None and r[4] < cut
                 and r[2] >= "2023-01-01")
        r[5] = float(r[5] + 0.25)
    c = combine(edited(one_eligible_label))
    assert rec(c, "F2023H2")["train"]["keys_sha256"] == rec(a, "F2023H2")["train"]["keys_sha256"]
    assert rec(c, "F2023H2")["train"]["matrix_sha256"] != rec(a, "F2023H2")["train"]["matrix_sha256"]
    assert rec(c, "F2023H2")["fitted"] != rec(a, "F2023H2")["fitted"]


def test_future_and_held_out_predictions_cannot_change_a_fit():
    src, a = base(), combine()

    def bump(rows_of):
        def fn(x):
            for r in x["forecasts"]["rows"]:
                if r[5] == FF.FORECAST and rows_of(r):
                    r[6] = float(r[6] * 1.5 + 0.01) if r[0] == RIDGE else float(min(0.99, r[6] * 0.5 + 0.2))
        return fn
    # predictions of the later fold
    later = combine(edited(bump(lambda r: r[2] == "F2024")))
    assert later["source"]["values_sha256"] != a["source"]["values_sha256"]
    assert rec(later, "F2023H2") == rec(a, "F2023H2")                  # everything, the comparison included
    assert rec(later, "F2024")["fitted"] == rec(a, "F2024")["fitted"]  # its own held-out rows are not its training
    assert rec(later, "F2024")["values_sha256"] != rec(a, "F2024")["values_sha256"]
    # predictions inside the evaluation fold, from 1 October on: the fit and every earlier row are unchanged
    mid = combine(edited(bump(lambda r: r[2] == "F2023H2" and r[4] >= "2023-10-01")))
    assert rec(mid, "F2023H2")["fitted"] == rec(a, "F2023H2")["fitted"]
    assert rec(mid, "F2023H2")["train"] == rec(a, "F2023H2")["train"]
    fa, fm = LE.forecast_frame(a), LE.forecast_frame(mid)
    t = fa.index.get_level_values("decision_time")
    before = np.asarray((fa.fold == "F2023H2").to_numpy() & (t < utc("2023-10-01")))
    after = np.asarray((fa.fold == "F2023H2").to_numpy() & (t >= utc("2023-10-01")) & (fa.status == LE.COMBINED).to_numpy())
    assert before.sum() > 250 and fm[before].equals(fa[before])
    assert (fm.learned[after] != fa.learned[after]).all() and after.sum() > 250
    # predictions in a training fold whose labels are not yet known at the cutoff (the purged rows)
    cut = utc(rec(a, "F2023H2")["training_cutoff"])
    purged = {(r[2], r[1]) for r in src["evaluation_labels"]["rows"]
              if r[0] == RIDGE and r[2] < "2023-07-01" and (r[4] is None or utc(r[4]) >= cut)}
    assert len(purged) > 50
    p = combine(edited(bump(lambda r: (r[4], r[3]) in purged)))
    assert same_fold(a, p, "F2023H2") and LE.forecast_frame(p)[np.asarray(fa.fold == "F2023H2")].equals(
        fa[np.asarray(fa.fold == "F2023H2")])
    # control: a prediction that is in the training rows does change the fit
    used = admitted(src, PLAN[0][1], "2023-07-01")[0][0]
    key = (used[0].isoformat(), used[1])
    q = combine(edited(bump(lambda r: (r[4], r[3]) == key)))
    assert rec(q, "F2023H2")["fitted"] != rec(a, "F2023H2")["fitted"]
    assert rec(q, "F2023H2")["train"]["keys_sha256"] == rec(a, "F2023H2")["train"]["keys_sha256"]


def test_end_to_end_later_bars_cannot_reach_an_earlier_combiner():
    raw, a = T.base_raw(), combine()
    # every bar from the last one of F2023H2 on is changed: I3 forecasts of earlier folds are identical, and so is
    # everything the F2023H2 combiner learned and produced
    later = combine(T.forecast({s: T.scaled_from(df, "2023-12-31", seed=11) for s, df in raw.items()}))
    assert later["source"]["sha256"] != a["source"]["sha256"]
    assert same_fold(a, later, "F2023H2") and rec(a, "F2023H2")["train"] == rec(later, "F2023H2")["train"]
    assert not same_fold(a, later, "F2024")                            # control
    # only held-out labels change (the Open of bars from F2023H2's cutoff on): same fit, same combined rows
    moved = combine(T.forecast({s: T.reopened_from(df, "2023-06-26", seed=21) for s, df in raw.items()}))
    assert same_fold(a, moved, "F2023H2") and rec(a, "F2023H2")["comparison"] != rec(moved, "F2023H2")["comparison"]
    assert rec(a, "F2024")["train"]["matrix_sha256"] != rec(moved, "F2024")["train"]["matrix_sha256"]
    # 40 more days of history: an artifact for F2023H2 replays on the longer source
    longer = T.forecast({s: T.extended(df, 40, seed=13 + i) for i, (s, df) in enumerate(raw.items())})
    first = combine(plan=PLAN[:1])
    assert LE.replay(first, longer) == {"reproduced": True, "values_sha256": first["values_sha256"],
                                        "source_identical": False, "labels_identical": True,
                                        "comparison_identical": True}
    refused("NOT_REPRODUCED", LE.replay, a, longer)                    # F2024 has new rows there
    both = combine(longer)
    assert rec(both, "F2024")["fitted"] == rec(a, "F2024")["fitted"]   # the fit is the same; rows were added
    assert rec(both, "F2024")["test"]["combined"] == rec(a, "F2024")["test"]["combined"] + 33


# ------------------------------------------------------------------------- determinism and replay
def test_a_rerun_and_any_row_order_give_the_same_result_and_replay_refuses_differences():
    src, a = base(), combine()
    assert combine() == a and combine(json.loads(json.dumps(src))) == a

    def shuffled(x):
        order = np.random.default_rng(5).permutation(len(x["forecasts"]["rows"]))
        x["forecasts"]["rows"] = [x["forecasts"]["rows"][i] for i in order]
        x["evaluation_labels"]["rows"] = [x["evaluation_labels"]["rows"][i] for i in order]
    mixed = edited(shuffled)
    FF.verify(mixed)
    b = combine(mixed)
    assert mixed["sha256"] != src["sha256"] and b["source"]["sha256"] != a["source"]["sha256"]
    for k in ("values_sha256", "labels_sha256", "comparison_sha256", "spec_sha256", "folds", "forecasts", "coverage"):
        assert b[k] == a[k], k
    # a run label is sealed with the artifact and is no part of its other identities
    stamped = combine(created_utc="2026-11-14T09:00:00+00:00")
    assert stamped["run"] == {"created_utc": "2026-11-14T09:00:00+00:00"} and stamped["sha256"] != a["sha256"]
    for k in ("values_sha256", "spec_sha256", "comparison_sha256", "folds", "source"):
        assert stamped[k] == a[k]
    assert LE.replay(a, src) == {"reproduced": True, "values_sha256": a["values_sha256"], "source_identical": True,
                                 "labels_identical": True, "comparison_identical": True}
    assert LE.replay(stamped, mixed)["source_identical"] is False
    refused("NOT_REPRODUCED", LE.replay, a, planted("complementary"))  # same specification, other forecasts
    other_spec = edited(lambda x: x["spec"].__setitem__("min_train_rows", 60))
    refused("SPEC_MISMATCH", LE.replay, a, other_spec)
    # the configuration is part of the specification; the data is not
    shas = {a["spec_sha256"], combine(plan=PLAN[:1])["spec_sha256"],
            combine(static_weights={RIDGE: 0.25, LOGIT: 0.75})["spec_sha256"],
            combine(constituents=(LOGIT, RIDGE))["spec_sha256"],
            combine(target_model=LOGIT)["spec_sha256"]}
    assert len(shas) == 5 and combine(planted("complementary"))["spec_sha256"] == a["spec_sha256"]
    as_up = combine(target_model=LOGIT)                                # the other declared target: y_up, same loss
    assert as_up["spec"]["target"] == "y_up" and as_up["spec"]["unit_transforms"] == {
        RIDGE: "fold_fitted_line", LOGIT: "identity"}


# ------------------------------------------------------------------------- times, execution, artifact
def test_the_close_open_boundary_grants_no_fill_and_no_account_is_simulated():
    a = combine()
    f = LE.forecast_frame(a)
    made = f[f.status == LE.COMBINED]
    assert (made.combined_available_at == made.index.get_level_values("decision_time")).all()
    t = utc("2024-01-01")                                              # close of the 31 December bar, open of the next
    key = (t, "BTCUSDT")
    assert f.loc[key].fold == "F2024" and f.loc[key].combined_available_at == t
    assert key not in LE.known_strictly_before(a, t).index             # not known before that open
    assert key in LE.known_strictly_before(a, t + pd.Timedelta(1, "ns")).index
    assert (LE.known_strictly_before(a, t).combined_available_at < t).all()
    ex = a["execution"]
    assert ex["grants_simulated_fill"] is False and ex["fill_rule"] is None and ex["account_simulated"] is False
    assert a["times"]["source_rule"] == FF.AVAILABILITY_RULE
    assert not any(k in a for k in ("account", "equity", "trades", "orders", "pnl", "positions"))
    for section, field in (("execution", "grants_simulated_fill"), ("execution", "account_simulated"),
                           ("evidence", "eligible_forward_observation")):
        bad = copy.deepcopy(a)
        bad[section][field] = True
        refused("ARTIFACT_INVALID", LE.verify, reseal4(bad))
    claims = copy.deepcopy(a)
    claims["evidence"]["claims"] = "learned beats static"
    refused("ARTIFACT_INVALID", LE.verify, reseal4(claims))


def test_the_artifact_verifies_round_trips_and_refuses_tampering():
    a = combine()
    assert LE.verify(a) == {"artifact": LE.ARTIFACT_VERSION, "sha256": a["sha256"], "spec_sha256": a["spec_sha256"],
                            "values_sha256": a["values_sha256"], "source_sha256": base()["sha256"], "rows": 1065,
                            "combined": 1057}
    data = LE.to_bytes(a)
    back = json.loads(data.decode("utf-8"))
    assert back == a and LE.to_bytes(back) == data and data.endswith(b"\n") and b"NaN" not in data
    assert LE.forecast_frame(back).equals(LE.forecast_frame(a))        # every float, bit for bit
    assert set(a["software"]) == {"python", "numpy", "pandas", "learned_ensemble_sha256"}
    rows = a["forecasts"]["rows"]
    i = next(n for n, r in enumerate(rows) if r[3] == LE.COMBINED and r[0] == "F2023H2")

    def edit(fn, seal=True):
        bad = copy.deepcopy(a)
        fn(bad)
        return reseal4(bad) if seal else bad

    def outside(x):
        x["forecasts"]["rows"][i][2] = x["forecasts"]["rows"][i][-1] = "2024-02-01T12:00:00+00:00"
        x["evaluation_labels"]["rows"][i][1] = "2024-02-01T12:00:00+00:00"
        x["forecasts"]["rows"].sort(key=lambda r: (r[2], r[1]))
        x["evaluation_labels"]["rows"].sort(key=lambda r: (r[1], r[0]))

    cases = {
        "value changed, old seal": (edit(lambda x: x["forecasts"]["rows"][i].__setitem__(4, 0.5), seal=False),
                                    "ARTIFACT_INVALID"),
        "comparison changed, old seal": (edit(lambda x: x["comparison"]["pooled"].__setitem__("rows", 1), seal=False),
                                         "ARTIFACT_INVALID"),
        "seal only": (edit(lambda x: x.__setitem__("sha256", "0" * 64), seal=False), "ARTIFACT_INVALID"),
        "duplicate key": (edit(lambda x: (x["forecasts"]["rows"].append(list(rows[i])), x["evaluation_labels"][
            "rows"].append(list(a["evaluation_labels"]["rows"][i])))), "DUPLICATE_KEY"),
        "row outside its fold": (edit(outside), "ARTIFACT_INVALID"),
        "published at another time": (edit(lambda x: x["forecasts"]["rows"][i].__setitem__(
            -1, "2020-01-01T00:00:00+00:00")), "ARTIFACT_INVALID"),
        "non-finite value": (edit(lambda x: x["forecasts"]["rows"][i].__setitem__(4, None)), "ARTIFACT_INVALID"),
        "labels of other keys": (edit(lambda x: x["evaluation_labels"]["rows"].pop()), "ARTIFACT_INVALID"),
        "training up to the cutoff": (edit(lambda x: x["folds"][0]["train"].__setitem__(
            "latest_label_end", x["folds"][0]["training_cutoff"])), "ARTIFACT_INVALID"),
        "another embargo": (edit(lambda x: x["spec"].__setitem__("embargo", "1 days 00:00:00")), "ARTIFACT_INVALID"),
        "a fit and its hash apart": (edit(lambda x: x["folds"][0].__setitem__("fitted_sha256", "0" * 64) or
                                          x.__setitem__("sha256", LE._sha(LE._canonical(
                                              {k: v for k, v in x.items() if k != "sha256"}))), seal=False),
                                     "ARTIFACT_INVALID"),
        "a later fold as training": (edit(lambda x: x["spec"]["plan"][0]["train"].append("F2024")),
                                     "TRAIN_FOLD_NOT_EARLIER"),
        "a fold record removed": (edit(lambda x: x["folds"].pop()), "ARTIFACT_INVALID"),
        "a refused fold with forecasts": (edit(lambda x: x["folds"][0].update(
            status=LE.REFUSED, refusal=LE.INSUFFICIENT_TRAINING, fitted=None)), "ARTIFACT_INVALID"),
        "another method": (edit(lambda x: x["spec"].__setitem__("method", "something else")), "ARTIFACT_INVALID"),
        "another source specification": (edit(lambda x: x["source"].__setitem__("spec_sha256", "0" * 64)),
                                         "ARTIFACT_INVALID"),
        "a section removed": (edit(lambda x: x.pop("source")), "ARTIFACT_INVALID"),
        "another format": (edit(lambda x: x.__setitem__("artifact", "of2.i4.learned_ensemble.v0")),
                           "ARTIFACT_INVALID"),
    }
    for name, (bad, code) in cases.items():
        e = refused(code, LE.verify, bad)
        for fn in (LE.forecast_frame, LE.to_bytes, lambda x: LE.replay(x, base())):
            assert refused(code, fn, bad).code == e.code, name


# ------------------------------------------------------------------------- boundary
def test_the_module_is_offline_research_code_that_reads_the_source_as_data():
    path = os.path.join(ROOT, "research", "learned_ensemble.py")
    src = open(path, encoding="utf-8").read()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {x.name.split(".")[0] for x in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert mods <= {"__future__", "hashlib", "json", "math", "platform", "typing", "numpy", "pandas"}, mods
    for bad in ("requests", "urllib", "socket", "subprocess", "place_order", "API_SECRET", "allow_trading",
                "LIVE_TRADING_LOCKED", "os.environ", "to_csv", "to_parquet", "state/", "read_csv", "load_universe",
                "joblib", "pickle", "datetime.now", "time.time", "random", "sklearn", "xgboost", "import os",
                "portfolio", "paper_trader", "forward_shadow"):
        assert bad not in src, bad
    assert re.findall(r"\bopen\(([^)]*)\)", src) == ['__file__, "rb"']    # its own source, for the code fingerprint
    for mod in ("fold_forecast", "feature_contract"):                  # the I3 and I2 code is not imported
        assert not re.search(rf"^\s*(from|import)\s+(research\.)?{mod}\b", src, re.M), mod
    users = []
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in (".git", ".venv", "venv", "__pycache__", "tests", "state", "data")]
        for fn in files:
            if fn.endswith(".py") and fn != "learned_ensemble.py":
                text = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if re.search(r"^\s*(from|import)\s+(research\.)?learned_ensemble\b", text, re.M):
                    users.append(os.path.relpath(os.path.join(d, fn), ROOT))
    assert users == []
