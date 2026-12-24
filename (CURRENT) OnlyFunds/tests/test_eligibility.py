"""ml_promotion drawdown check: missing, None or non-numeric worst_max_dd_pct is a rejection reason, not a crash."""
import logging

import numpy as np
import pandas as pd
import pytest

from core import eligibility as E

ELIG_OK = {"eligible": True, "reasons": ["ok"], "evidence": {}}
MODEL_OK = {"useful": True, "validation_auc": 0.6}


def pooled(trades, exp, dd=5.0):
    """A passing pooled VAL result; dd=... sets worst_max_dd_pct."""
    return {"trades": trades, "expectancy_r": exp, "worst_max_dd_pct": dd,
            "per_coin": pd.DataFrame({"net_return_pct": [1.0, 2.0], "max_dd_pct": [5.0, 5.0]}),
            "by_year": pd.DataFrame({"trades": [trades // 2, trades - trades // 2], "expectancy_r": [exp, exp]},
                                    index=[2023, 2024])}


@pytest.fixture
def samples():
    rng = np.random.default_rng(1)
    return rng.normal(0.05, 1, 800), rng.normal(0.35, 1, 600)


def run(base, ml, samples):
    base_r, ml_r = samples
    return E.ml_promotion(base, ml, base_r, ml_r, MODEL_OK, ELIG_OK)


def dd_reasons(d):
    return [r for r in d["reasons"] if "drawdown" in r]


def test_control_case_promotes(samples):
    d = run(pooled(800, 0.05, dd=6.0), pooled(600, 0.35, dd=5.0), samples)
    assert d["promoted"], d["reasons"]
    assert dd_reasons(d) == []


def test_equal_drawdown_adds_no_reason(samples):
    d = run(pooled(800, 0.05, dd=5.0), pooled(600, 0.35, dd=5.0), samples)
    assert dd_reasons(d) == [] and d["promoted"], d["reasons"]


def test_worse_drawdown_reason_is_formatted(samples):
    d = run(pooled(800, 0.05, dd=6.0), pooled(600, 0.35, dd=9.0), samples)
    assert not d["promoted"]
    assert dd_reasons(d) == ["worse drawdown (ML 9.00% vs base 6.00%)"]


@pytest.mark.parametrize("side", ["ML", "base"])
def test_missing_drawdown_rejects_and_names_side(samples, side, caplog):
    base, ml = pooled(800, 0.05, dd=6.0), pooled(600, 0.35, dd=5.0)
    del (ml if side == "ML" else base)["worst_max_dd_pct"]
    with caplog.at_level(logging.WARNING, logger="core.eligibility"):
        d = run(base, ml, samples)
    assert not d["promoted"]
    assert dd_reasons(d) == [f"drawdown cannot be compared: {side} worst_max_dd_pct is missing"]
    assert f"{side} worst_max_dd_pct is missing" in caplog.text


@pytest.mark.parametrize("side", ["ML", "base"])
def test_none_drawdown_rejects_and_names_side(samples, side):
    base, ml = pooled(800, 0.05, dd=6.0), pooled(600, 0.35, dd=5.0)
    (ml if side == "ML" else base)["worst_max_dd_pct"] = None
    d = run(base, ml, samples)
    assert not d["promoted"]
    assert dd_reasons(d) == [f"drawdown cannot be compared: {side} worst_max_dd_pct is None"]
    assert d["evidence"]["worst_dd_ml" if side == "ML" else "worst_dd_base"] is None


def test_both_missing_lists_both_sides(samples):
    base, ml = pooled(800, 0.05), pooled(600, 0.35)
    del ml["worst_max_dd_pct"]
    base["worst_max_dd_pct"] = None
    d = run(base, ml, samples)
    assert dd_reasons(d) == ["drawdown cannot be compared: ML worst_max_dd_pct is missing; "
                             "base worst_max_dd_pct is None"]


@pytest.mark.parametrize("bad, text", [("abc", "not a number: 'abc'"), ([1], "not a number: [1]"),
                                       (float("nan"), "not finite: nan")])
def test_malformed_drawdown_rejects(samples, bad, text):
    d = run(pooled(800, 0.05, dd=6.0), pooled(600, 0.35, dd=bad), samples)
    assert not d["promoted"]
    assert dd_reasons(d) == [f"drawdown cannot be compared: ML worst_max_dd_pct is {text}"]


def test_numeric_strings_and_numpy_values_are_accepted(samples):
    d = run(pooled(800, 0.05, dd=np.float64(6.0)), pooled(600, 0.35, dd="5.5"), samples)
    assert dd_reasons(d) == [] and d["promoted"], d["reasons"]


# --- model AUC in the "not useful" reason: None, missing or non-numeric must not crash the gate ---

def run_model(model_report, samples):
    base_r, ml_r = samples
    return E.ml_promotion(pooled(800, 0.05, dd=6.0), pooled(600, 0.35, dd=5.0), base_r, ml_r,
                          model_report, ELIG_OK, {"ml_require_model_useful": True})


def auc_reasons(d):
    return [r for r in d["reasons"] if "AUC" in r]


def test_none_auc_gives_nan_reason_not_typeerror(samples):
    d = run_model({"useful": False, "validation_auc": None}, samples)
    assert not d["promoted"]
    assert auc_reasons(d) == ["model's own held-out check says not useful (AUC nan)"]
    assert d["evidence"]["model_auc"] is None


def test_missing_auc_gives_nan_reason(samples):
    d = run_model({"useful": False}, samples)
    assert not d["promoted"]
    assert auc_reasons(d) == ["model's own held-out check says not useful (AUC nan)"]


def test_non_numeric_auc_is_logged_and_gives_nan(samples, caplog):
    with caplog.at_level(logging.WARNING, logger="core.eligibility"):
        d = run_model({"useful": False, "validation_auc": "high"}, samples)
    assert not d["promoted"]
    assert auc_reasons(d) == ["model's own held-out check says not useful (AUC nan)"]
    assert "ml_promotion" in caplog.text and "'high'" in caplog.text


def test_numeric_auc_still_shown_to_three_decimals(samples):
    d = run_model({"useful": False, "validation_auc": 0.51234}, samples)
    assert auc_reasons(d) == ["model's own held-out check says not useful (AUC 0.512)"]
    d = run_model({"useful": False, "validation_auc": np.float64(0.5)}, samples)
    assert auc_reasons(d) == ["model's own held-out check says not useful (AUC 0.500)"]


def test_useful_model_adds_no_auc_reason_even_when_auc_is_none(samples):
    d = run_model({"useful": True, "validation_auc": None}, samples)
    assert auc_reasons(d) == [] and d["promoted"], d["reasons"]
