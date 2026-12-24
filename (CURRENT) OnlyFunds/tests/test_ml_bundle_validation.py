"""Batch 1 v3 (independent review): an ML bundle counts as a model only if core.ml_filter can actually use it.

What core.ml_filter requires (load_bundle / predict_proba):
- a dict whose ``report`` is a dict with ``version == MODEL_VERSION``;
- ``features``: the column names passed to the model, all built by ``build_features`` (``FEATURES``);
- ``model``: an object whose ``predict_proba(X)`` returns one row per input row and a column per class
  (``[:, 1]`` is read).
Anything else is "invalid": ML off in both accounts, and refused by PaperTrader. v6: "validated" now also needs
independent verification, which does not exist yet, so every usable model is "unvalidated" and refused by the
approved account. The ``verify`` fixture stands in for a future verifier to keep the validated path tested.

Covers ml_bundle_status / ml_bundle_problem, resolve_ml_bundle, direct PaperTrader construction, the
run_paper.py construction path, and the Streamlit make_trader path. Offline.
"""
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from core import ml_filter
from core.core_signals import generate_signals
from core.ml_filter import FEATURES, MODEL_VERSION
from core.paper_trader import PaperSettings, PaperTrader
from core.risk_manager import RiskLimits
from core.strategy_approval import (APPROVED, EXPERIMENTAL, MLNotApproved, ml_bundle_problem, ml_bundle_status,
                                    ml_evidence_problem, ml_evidence_summary, ml_independent_verification_problem,
                                    resolve_ml_bundle)
from core.trade_execution import LIVE_TRADING_LOCKED
from tests.synthetic import synthetic_ohlcv
from tests.test_app import app_env  # noqa: F401  (fixture)
from tests.test_cli import fake_exchange  # noqa: F401  (fixture)
from tests.test_paper_safety import actions, run
from tests.test_paper_safety_corrections import (USEFUL, USELESS, app_capture, fake_bundle,  # noqa: F401
                                                 runner_capture, verify)
from tests.test_paper_trader import Market, no_network  # noqa: F401  (fixture)

MODES = (APPROVED, EXPERIMENTAL)
APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ models that are not usable
class NotCallable:
    predict_proba = 5


class Raises:
    def predict_proba(self, X):
        raise RuntimeError("model is broken")


class Returns:
    def __init__(self, fn):
        self.fn = fn

    def predict_proba(self, X):
        return self.fn(len(X))


class HostileAttributes:
    def __getattr__(self, name):
        raise RuntimeError(f"attribute {name} exploded")


class Unbound:        # passing the class instead of an instance: predict_proba is not usable as model.predict_proba(X)
    def predict_proba(self, X):
        return np.tile([0.2, 0.8], (len(X), 1))


class ZeroOnly:       # fine on an all-zero row, raises on anything else (the v3 single zero-row probe missed this)
    def predict_proba(self, X):
        if np.any(np.asarray(X, dtype=float) != 0):
            raise RuntimeError("cannot score non-zero input")
        return np.tile([0.2, 0.8], (len(X), 1))


class WithClasses:
    def __init__(self, classes):
        self.classes_ = np.array(classes)

    def predict_proba(self, X):
        k = len(self.classes_)
        return np.full((len(X), k), 1.0 / k)


class RealDataOnly:   # well-behaved on small probe values, returns ``value`` once it sees real-scale RSI (> 10)
    def __init__(self, value):
        self.value = value

    def predict_proba(self, X):
        p = self.value if float(np.abs(X["rsi"]).max()) > 10 else 0.8
        return np.tile([1 - min(p, 1.0), p], (len(X), 1))


def sklearn_model(columns, p_positive=0.5, seed=0, n_classes=2):
    """A real fitted HistGradientBoostingClassifier (the class train_filter uses), fitted on ``columns``."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(300, len(columns))), columns=list(columns))
    if n_classes == 2:
        y = (rng.random(300) < p_positive).astype(int)
        y[:2] = [0, 1]                                  # always two classes
    else:
        y = rng.integers(0, n_classes, 300)
    return HistGradientBoostingClassifier(max_iter=20, random_state=seed).fit(X, y)


def bundle(useful=True, **override):
    """The valid test bundle with some fields replaced (``report_over`` changes report keys)."""
    b = fake_bundle(useful)
    report_over = override.pop("report_over", None)
    if report_over is not None:
        b["report"] = dict(b["report"], **report_over)
    b.update(override)
    return b


def without(key, useful=True):
    b = fake_bundle(useful)
    del b[key]
    return b


def report_without(key, useful=True):
    b = fake_bundle(useful)
    del b["report"][key]
    return b


# Every case is offered with useful=True, the strongest claim: none may ever become "validated".
MALFORMED = {
    # the reviewer's examples
    "reviewer_example_model_none": {"model": None, "report": {"useful": True}},
    "model_none_full_bundle": bundle(model=None),
    "model_int": bundle(model=1),
    "model_object": bundle(model=object()),
    "model_str": bundle(model="model"),
    "model_key_missing": without("model"),
    # predict_proba missing, not callable, or not usable
    "predict_proba_not_callable": bundle(model=NotCallable()),
    "model_class_not_instance": bundle(model=Unbound),
    "predict_proba_raises": bundle(model=Raises()),
    "predict_proba_1d": bundle(model=Returns(lambda n: np.full(n, 0.8))),
    "predict_proba_one_column": bundle(model=Returns(lambda n: np.full((n, 1), 0.8))),
    "predict_proba_wrong_rows": bundle(model=Returns(lambda n: np.tile([0.2, 0.8], (n + 1, 1)))),
    "predict_proba_nan": bundle(model=Returns(lambda n: np.full((n, 2), np.nan))),
    "predict_proba_inf": bundle(model=Returns(lambda n: np.tile([0.0, np.inf], (n, 1)))),
    "predict_proba_out_of_range": bundle(model=Returns(lambda n: np.tile([-0.5, 1.5], (n, 1)))),
    "predict_proba_strings": bundle(model=Returns(lambda n: [["a", "b"]] * n)),
    "predict_proba_none": bundle(model=Returns(lambda n: None)),
    "model_hostile_attributes": bundle(model=HostileAttributes()),
    # found by the independent audit of v3: these passed the single zero-row probe, then crashed or misread
    "predict_proba_always_one_row": bundle(model=Returns(lambda n: np.array([[0.2, 0.8]]))),
    "predict_proba_list": bundle(model=Returns(lambda n: [[0.2, 0.8]] * n)),
    "predict_proba_dataframe": bundle(model=Returns(lambda n: pd.DataFrame(np.tile([0.2, 0.8], (n, 1))))),
    "predict_proba_zero_input_only": bundle(model=ZeroOnly()),
    "model_three_classes": bundle(model=WithClasses([0, 1, 2])),
    "model_classes_reversed": bundle(model=WithClasses([1, 0])),
    "sklearn_three_classes": bundle(model=sklearn_model(FEATURES, n_classes=3)),
    # a real fitted model that does not match the bundle's feature list
    "sklearn_fitted_on_fewer_features": bundle(model=sklearn_model(FEATURES[:3])),
    "sklearn_fitted_on_other_column_order": bundle(model=sklearn_model(list(reversed(FEATURES)))),
    # features
    "features_missing": without("features"),
    "features_tuple": bundle(features=tuple(FEATURES)),      # pandas reads a tuple as ONE column label
    "features_none": bundle(features=None),
    "features_empty": bundle(features=[]),
    "features_string": bundle(features="rsi"),
    "features_not_strings": bundle(features=[1, 2, 3]),
    "features_duplicated": bundle(features=list(FEATURES) + ["rsi"]),
    "features_unknown_name": bundle(features=list(FEATURES[:-1]) + ["not_a_feature"]),
    # report
    "report_missing": without("report"),
    "report_none": bundle(report=None),
    "report_list": bundle(report=[("useful", True)]),
    "report_version_missing": report_without("version"),
    "report_version_old": bundle(report_over={"version": MODEL_VERSION - 1}),
    "report_version_str": bundle(report_over={"version": str(MODEL_VERSION)}),
    "report_version_test": bundle(report_over={"version": "test"}),
    # not a dict at all
    "bundle_list": [USEFUL["model"], FEATURES, USEFUL["report"]],
    "bundle_str": "ml_filter.pkl",
    "bundle_int": 7,
}
CASES = sorted(MALFORMED)


def _settings(tmp_path, mode, use_ml=True):
    return PaperSettings(mode=mode, use_ml=use_ml, risk=RiskLimits(kill_switch_file=str(tmp_path / "KS")))


# ------------------------------------------------------------------ status function
@pytest.mark.parametrize("case", CASES)
def test_malformed_bundle_is_invalid(case):
    b = MALFORMED[case]
    assert ml_bundle_status(b) == "invalid"
    problem = ml_bundle_problem(b)
    assert isinstance(problem, str) and problem


def test_reviewer_example_is_not_validated():
    b = {"model": None, "report": {"useful": True}}
    assert ml_bundle_status(b) == "invalid"
    assert ml_bundle_status(bundle(model=None)) == "invalid"      # even with every other field correct
    assert "no model" in ml_bundle_problem(bundle(model=None))


def test_integer_or_arbitrary_object_is_not_a_model():
    for model in (0, 1, 3.5, object(), "model", [1, 2], {"predict_proba": lambda X: X}):
        assert ml_bundle_status(bundle(model=model)) == "invalid", model
        assert "predict_proba" in ml_bundle_problem(bundle(model=model))


def test_model_without_callable_predict_proba():
    assert "no callable predict_proba" in ml_bundle_problem(bundle(model=NotCallable()))
    assert ml_bundle_status(bundle(model=NotCallable())) == "invalid"


def test_valid_models_keep_the_existing_rule(verify):
    # a duck-typed model with the interface ml_filter.predict_proba uses
    assert ml_bundle_problem(USEFUL) is None and ml_bundle_problem(USELESS) is None
    # v6: passing the screening thresholds in its own report is not validation
    assert ml_bundle_status(USEFUL) == "unvalidated" and ml_bundle_status(USELESS) == "unvalidated"
    real = bundle(model=sklearn_model(FEATURES))           # a real fitted scikit-learn model, as train_filter builds it
    np_version = bundle(report_over={"version": np.int64(MODEL_VERSION)})
    assert ml_bundle_problem(real) is None and ml_bundle_status(real) == "unvalidated"
    # once independently verified (simulated), the existing rule applies unchanged
    verify(USEFUL, USELESS, real, np_version)
    assert ml_bundle_status(USEFUL) == "validated" and ml_bundle_status(USELESS) == "unvalidated"
    assert ml_bundle_status(real) == "validated"
    assert ml_bundle_status(bundle(False, model=sklearn_model(FEATURES))) == "unvalidated"
    # only useful is True counts as validated
    for useful in ("yes", 1, None, np.bool_(True)):
        b = bundle(report_over={"useful": useful})
        verify(b)
        assert ml_bundle_status(b) == "unvalidated", useful
    # numpy integer versions are the same version
    assert ml_bundle_status(np_version) == "validated"


# ------------------------------------------------------------------ the check agrees with the real prediction path
REAL_SIG = None


def real_sig():
    global REAL_SIG
    if REAL_SIG is None:
        REAL_SIG = generate_signals(synthetic_ohlcv(600, seed=3))
    return REAL_SIG


def real_path(b):
    """core.ml_filter.predict_proba on real generated signals: the call PaperTrader makes."""
    return ml_filter.predict_proba(b, real_sig())


CRASHES_IN_REAL_PATH = [
    "model_none_full_bundle", "model_int", "model_object", "model_str", "model_key_missing",
    "predict_proba_not_callable", "model_class_not_instance", "predict_proba_raises", "predict_proba_1d",
    "predict_proba_one_column", "predict_proba_wrong_rows", "predict_proba_strings", "predict_proba_none",
    "model_hostile_attributes", "predict_proba_always_one_row", "predict_proba_list", "predict_proba_dataframe",
    "predict_proba_zero_input_only", "sklearn_fitted_on_fewer_features", "sklearn_fitted_on_other_column_order",
    "features_missing", "features_tuple", "features_not_strings", "features_unknown_name",
]


@pytest.mark.parametrize("case", CRASHES_IN_REAL_PATH)
def test_every_bundle_that_crashes_the_real_path_is_rejected(case):
    with pytest.raises(Exception):
        real_path(MALFORMED[case])
    assert ml_bundle_status(MALFORMED[case]) == "invalid"


@pytest.mark.parametrize("name", ["duck_useful", "duck_useless", "sklearn_useful", "sklearn_useless", "np_version"])
def test_every_accepted_bundle_runs_through_the_real_path(name):
    b = {"duck_useful": USEFUL, "duck_useless": USELESS,
         "sklearn_useful": bundle(True, model=sklearn_model(FEATURES)),
         "sklearn_useless": bundle(False, model=sklearn_model(FEATURES)),
         "np_version": bundle(report_over={"version": np.int64(MODEL_VERSION)})}[name]
    assert ml_bundle_problem(b) is None
    p = real_path(b).dropna()
    assert len(p) > 400 and p.between(0, 1).all()


@pytest.mark.parametrize("value", [5.0, float("inf")])
def test_trader_refuses_entries_when_a_model_misbehaves_only_on_real_data(tmp_path, value):
    """No probe can see future market data: a model that is fine on the probe and returns ``value`` on real-scale
    input passes the check, so PaperTrader refuses the entry at the point of use (fail closed)."""
    b = bundle(False, model=RealDataOnly(value))
    assert ml_bundle_status(b) == "unvalidated"              # the check cannot catch it: documented limit
    assert real_path(b).dropna().max() == value
    m = Market()
    s = _settings(tmp_path, EXPERIMENTAL)
    s.interval, s.lookback = "5m", 400
    s.risk = RiskLimits(kill_switch_file=str(tmp_path / "KS"), max_drawdown_pct=0.5, max_daily_loss_pct=0.5,
                        max_cost_to_risk=10.0)
    t = PaperTrader(s, str(tmp_path), data_fn=m.klines, price_fn=m.price, now_fn=m.now, ml_bundle=b)
    out = run(t, m, 600, ["SYN"])
    refused = [d for d in actions(out, "SYN", "ERROR") if "not a probability" in d["reason"]]
    assert refused, "the trader never consulted the model"
    assert not actions(out, "SYN", "BUY") and not t.ledger["positions"]


def test_status_check_does_not_change_the_bundle():
    real = bundle(model=sklearn_model(FEATURES))
    before = (dict(real["report"]), list(real["features"]), real["model"])
    ml_bundle_status(real)
    assert (real["report"], real["features"], real["model"]) == before


def test_real_trained_bundle_from_train_filter_is_usable(tmp_path):
    """End to end with the existing implementation: train_filter -> save -> load_bundle -> status."""
    frames = {f"P{i}": synthetic_ohlcv(3000, seed=100 + i, cycle=0) for i in range(3)}
    ml_filter.train_filter(frames, save_path=str(tmp_path / "m.pkl"))
    from core import model_integrity
    with pytest.raises(model_integrity.ModelRefused, match="fingerprint"):      # saved but not recorded: refused
        ml_filter.load_bundle(str(tmp_path / "m.pkl"))
    model_integrity.record(str(tmp_path / "m.pkl"))                             # what every app caller that saves a model does
    loaded = ml_filter.load_bundle(str(tmp_path / "m.pkl"))
    assert loaded is not None and ml_bundle_problem(loaded) is None
    # v6: whatever its own report says, a freshly trained model is not independently verified
    assert ml_independent_verification_problem(loaded)
    assert ml_bundle_status(loaded) == "unvalidated"
    d = resolve_ml_bundle(EXPERIMENTAL, True, lambda: loaded)
    assert d.bundle is loaded and d.use_ml and d.status == "unvalidated"
    d = resolve_ml_bundle(APPROVED, True, lambda: loaded)
    assert (d.bundle, d.use_ml, d.status) == (None, False, "off")


# ------------------------------------------------------------------ the shared rule
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", CASES)
def test_resolve_ml_bundle_turns_malformed_models_off(case, mode):
    d = resolve_ml_bundle(mode, True, lambda: MALFORMED[case])
    assert (d.bundle, d.use_ml, d.status) == (None, False, "off")
    assert "malformed or unusable" in d.reason


@pytest.mark.parametrize("mode,useful,verified,use_ml,status", [
    (APPROVED, True, True, True, "validated"),        # independently verified (simulated)
    (APPROVED, True, False, False, "off"),            # v6: screening passed, self-reported: refused
    (APPROVED, False, True, False, "off"),            # no screening pass: refused by the approved account
    (EXPERIMENTAL, True, True, True, "validated"),
    (EXPERIMENTAL, True, False, True, "unvalidated"), # v6: allowed only here, labelled
    (EXPERIMENTAL, False, False, True, "unvalidated"),
])
@pytest.mark.parametrize("kind", ["duck_typed", "sklearn"])
def test_resolve_ml_bundle_valid_models(verify, kind, mode, useful, verified, use_ml, status):
    b = fake_bundle(useful) if kind == "duck_typed" else bundle(useful, model=sklearn_model(FEATURES))
    if verified:
        verify(b)
    d = resolve_ml_bundle(mode, True, lambda: b)
    assert (d.use_ml, d.status, d.bundle is b) == (use_ml, status, use_ml)
    if status != "validated":
        assert "NOT validated" in d.reason


# ------------------------------------------------------------------ direct PaperTrader construction
@pytest.mark.parametrize("use_ml", [True, False])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", CASES)
def test_trader_refuses_malformed_bundle(tmp_path, case, mode, use_ml):
    with pytest.raises(ValueError, match="not a usable ML filter") as err:
        PaperTrader(_settings(tmp_path, mode, use_ml), str(tmp_path), data_fn=lambda *a: None,
                    ml_bundle=MALFORMED[case])
    assert not isinstance(err.value, MLNotApproved)     # refused as malformed, not as "no edge"


@pytest.mark.parametrize("mode,useful,verified,outcome", [
    (APPROVED, True, True, "validated"),
    (APPROVED, True, False, MLNotApproved),           # v6: self-reported screening pass only
    (APPROVED, False, True, MLNotApproved),
    (EXPERIMENTAL, True, True, "validated"),
    (EXPERIMENTAL, True, False, "unvalidated"),
    (EXPERIMENTAL, False, False, "unvalidated"),
])
@pytest.mark.parametrize("kind", ["duck_typed", "sklearn"])
def test_trader_accepts_valid_models_under_the_existing_rule(verify, tmp_path, kind, mode, useful, verified, outcome):
    b = fake_bundle(useful) if kind == "duck_typed" else bundle(useful, model=sklearn_model(FEATURES))
    if verified:
        verify(b)
    s = _settings(tmp_path, mode)
    if outcome is MLNotApproved:
        with pytest.raises(MLNotApproved):
            PaperTrader(s, str(tmp_path), data_fn=lambda *a: None, ml_bundle=b)
        return
    t = PaperTrader(s, str(tmp_path), data_fn=lambda *a: None, ml_bundle=b)
    assert s.use_ml is True and t.ml_status == outcome and t.metrics()["ml_filter"] == outcome


def test_valid_sklearn_model_runs_through_the_real_prediction_path(tmp_path):
    """A genuine fitted model passes the check and is then used by ml_filter.predict_proba inside the trader."""
    model = sklearn_model(FEATURES, p_positive=0.03)      # mostly negatives: low probabilities, entries filtered
    b = bundle(False, model=model)
    sig = generate_signals(synthetic_ohlcv(600, seed=3))
    p = ml_filter.predict_proba(b, sig).dropna()
    assert len(p) and p.between(0, 1).all()

    m = Market()
    s = _settings(tmp_path, EXPERIMENTAL)
    s.interval, s.lookback = "5m", 400
    s.risk = RiskLimits(kill_switch_file=str(tmp_path / "KS"), max_drawdown_pct=0.5, max_daily_loss_pct=0.5,
                        max_cost_to_risk=10.0)
    t = PaperTrader(s, str(tmp_path), data_fn=m.klines, price_fn=m.price, now_fn=m.now, ml_bundle=b)
    out = run(t, m, 600, ["SYN"])
    assert not actions(out, "SYN", "ERROR")
    used = actions(out, "SYN", "FILTERED")
    assert used, "the real model was never consulted"
    assert all(0 <= d["ml_proba"] < s.ml_threshold and d["ml_validated"] is False for d in used)


# ------------------------------------------------------------------ run_paper.py (CLI) construction path
CLI_CASES = ["reviewer_example_model_none", "model_int", "model_object", "predict_proba_not_callable",
             "predict_proba_raises", "features_missing", "report_version_old"]


@pytest.mark.parametrize("experimental", [False, True])
@pytest.mark.parametrize("case", CLI_CASES)
def test_run_paper_turns_malformed_models_off(runner_capture, monkeypatch, case, experimental):
    run_paper, made = runner_capture
    monkeypatch.setattr(run_paper, "load_bundle", lambda path: MALFORMED[case])
    args = ["--pairs", "BTCUSDT", "--steps", "1", "--every", "0"] + (["--experimental"] if experimental else [])
    assert run_paper.main(args) == 0
    assert len(made) == 1
    got = made[0]
    assert got["mode"] == (EXPERIMENTAL if experimental else APPROVED)
    assert (got["use_ml"], got["ml_status"], got["bundle"]) == (False, "off", None)


@pytest.mark.parametrize("experimental,useful,verified,use_ml,status", [
    (False, True, True, True, "validated"),
    (False, True, False, False, "off"),               # v6: screening pass alone is refused
    (False, False, False, False, "off"),
    (True, True, False, True, "unvalidated"),
    (True, False, False, True, "unvalidated"),
])
def test_run_paper_still_accepts_a_real_sklearn_model(verify, runner_capture, monkeypatch, experimental, useful,
                                                      verified, use_ml, status):
    run_paper, made = runner_capture
    b = bundle(useful, model=sklearn_model(FEATURES))
    if verified:
        verify(b)
    monkeypatch.setattr(run_paper, "load_bundle", lambda path: b)
    args = ["--pairs", "BTCUSDT", "--steps", "1", "--every", "0"] + (["--experimental"] if experimental else [])
    assert run_paper.main(args) == 0
    got = made[0]
    assert (got["use_ml"], got["ml_status"], got["bundle"] is b) == (use_ml, status, use_ml)


# ------------------------------------------------------------------ Streamlit make_trader construction path
@pytest.mark.parametrize("experimental", [False, True])
def test_app_turns_malformed_model_off(app_capture, monkeypatch, experimental):
    """The reviewer's example, with every display field present so only the model is wrong."""
    ml_filter_mod, made = app_capture
    b = bundle(model=None)
    monkeypatch.setattr(ml_filter_mod, "load_bundle", lambda path=None: b)
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(APP_ROOT, "main.py"), default_timeout=300)
    at.session_state["use_ml"] = True
    if experimental:
        at.session_state["paper_mode"] = EXPERIMENTAL
        at.session_state["paper_exp_ack"] = True
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    mode = EXPERIMENTAL if experimental else APPROVED
    paper = [d for d in made if d["mode"] == mode]
    assert paper, made
    assert all((d["use_ml"], d["ml_status"], d["bundle"]) == (False, "off", None) for d in made)
    # the ML tab says the model is unusable (not "independently verified") and the checkbox is off
    assert any("unusable" in e.value for e in at.error)
    assert not any("independently verified" in s.value for s in at.success)
    assert at.checkbox(key="use_ml").disabled


# ================================================================== v4: unsubstantiated claims and the ML tab
# ChatGPT review of v3 (ACCEPT WITH CORRECTIONS): the ML tab called load_bundle() unguarded, indexed display fields
# directly, and a report claiming useful=True without its validation figures still counted as validated.
EVIDENCE = ("validation_auc", "validation_expectancy_r_accepted", "validation_expectancy_r_all",
            "validation_accepted_trades")   # v5: the trade count edge_check needs is required too


def substantiated(model=None):
    """A usable bundle whose useful=True is backed by finite validation figures (what train_filter writes)."""
    b = bundle(True, model=model if model is not None else sklearn_model(FEATURES))
    b["report"].update(validation_auc=0.61, validation_expectancy_r_accepted=0.21, validation_expectancy_r_all=0.04,
                       validation_accepted_trades=40, trained_at="2026-11-03T00:00:00")
    return b


def report_only(useful, **fields):
    """A usable real model whose report has only the version, ``useful`` and the given fields."""
    b = bundle(useful, model=sklearn_model(FEATURES))
    b["report"] = {"version": MODEL_VERSION, "useful": useful, **fields}
    return b


@pytest.mark.parametrize("field", EVIDENCE)
@pytest.mark.parametrize("bad", ["missing", None, "0.9", float("nan"), float("inf"), float("-inf"), True, [0.6],
                                 {"v": 1}])
def test_useful_claim_without_valid_evidence_is_never_validated(field, bad):
    b = substantiated()
    if bad == "missing":
        del b["report"][field]
    else:
        b["report"][field] = bad
    assert ml_bundle_problem(b) is None                  # structurally usable ...
    assert ml_bundle_status(b) == "unvalidated"          # ... but the edge claim is not substantiated
    assert field in ml_evidence_problem(b["report"])
    d = resolve_ml_bundle(APPROVED, True, lambda: b)
    assert (d.bundle, d.use_ml, d.status) == (None, False, "off") and "claims useful=True" in d.reason
    d = resolve_ml_bundle(EXPERIMENTAL, True, lambda: b)
    assert (d.bundle is b, d.status) == (True, "unvalidated") and "NOT validated" in d.reason


def test_substantiated_claim_is_validated_and_numpy_numbers_count(verify):
    b = substantiated()
    assert ml_evidence_problem(b["report"]) is None                 # passes the screening thresholds ...
    assert ml_bundle_status(b) == "unvalidated"                      # ... v6: but that alone is not validation
    verify(b)
    assert ml_bundle_status(b) == "validated"
    b["report"].update(validation_auc=np.float64(0.6), validation_expectancy_r_accepted=np.float32(0.2),
                       validation_expectancy_r_all=np.int64(0))
    assert ml_bundle_status(b) == "validated"
    b["report"]["useful"] = np.bool_(True)               # the strict ``useful is True`` rule is unchanged
    assert ml_bundle_status(b) == "unvalidated"
    assert ml_evidence_problem(None) and ml_evidence_problem([1, 2])


@pytest.mark.parametrize("mode,outcome", [(APPROVED, MLNotApproved), (EXPERIMENTAL, "unvalidated")])
def test_trader_treats_an_unsubstantiated_claim_as_unvalidated(tmp_path, mode, outcome):
    b = report_only(True, trained_at="2026-11-03")       # claims useful=True, carries no evidence
    s = _settings(tmp_path, mode)
    if outcome is MLNotApproved:
        with pytest.raises(MLNotApproved):
            PaperTrader(s, str(tmp_path), data_fn=lambda *a: None, ml_bundle=b)
    else:
        t = PaperTrader(s, str(tmp_path), data_fn=lambda *a: None, ml_bundle=b)
        assert t.ml_status == "unvalidated" and t.metrics()["ml_filter"] == "unvalidated"


@pytest.mark.parametrize("report", [["useful", True], None, "useful=True", 7])
def test_real_load_bundle_raises_on_a_non_dict_report(tmp_path, report):
    """core.ml_filter.load_bundle refuses such a file by name, fingerprinted or not, and the paper path turns ML off."""
    import joblib
    from core import model_integrity
    path = str(tmp_path / "ml_filter.pkl")
    joblib.dump({"model": None, "features": list(FEATURES), "report": report}, path)
    with pytest.raises(model_integrity.ModelRefused, match="fingerprint"):
        ml_filter.load_bundle(path)
    model_integrity.record(path)
    with pytest.raises(model_integrity.ModelRefused, match="malformed bundle: 'report' is " + type(report).__name__):
        ml_filter.load_bundle(path)
    d = resolve_ml_bundle(APPROVED, True, lambda: ml_filter.load_bundle(path))     # the paper path catches it
    assert (d.bundle, d.status) == (None, "off") and "could not be loaded" in d.reason


def _ml_tab_run(app_env, experimental, saved=None, loader=None, monkeypatch=None):  # noqa: F811
    """Run the real app with use_ml requested; ``saved`` is written to the app's model file and read by the REAL
    load_bundle; ``loader`` (optional) replaces load_bundle instead."""
    import joblib
    from streamlit.testing.v1 import AppTest
    if saved is not None:
        os.makedirs(os.path.join(app_env, "state"), exist_ok=True)
        joblib.dump(saved, os.path.join(app_env, "state", "ml_filter.pkl"))
        from core import model_integrity
        model_integrity.record(os.path.join(app_env, "state", "ml_filter.pkl"))   # as the app does after training
    if loader is not None:
        monkeypatch.setattr(ml_filter, "load_bundle", loader)
    at = AppTest.from_file(os.path.join(APP_ROOT, "main.py"), default_timeout=300)
    at.session_state["use_ml"] = True
    if experimental:
        at.session_state["paper_mode"] = EXPERIMENTAL
        at.session_state["paper_exp_ack"] = True
    at.run()
    assert not at.exception, [e.value for e in at.exception]       # never an uncaught Streamlit exception
    return at


def _paper_traders(made, experimental):
    mode = EXPERIMENTAL if experimental else APPROVED
    paper = [d for d in made if d["mode"] == mode]
    assert paper, made
    return paper


@pytest.mark.parametrize("experimental", [False, True])
@pytest.mark.parametrize("report", [["useful", True], None, "useful=True"])
def test_app_survives_a_saved_model_whose_loader_raises(app_env, app_capture, experimental, report):  # noqa: F811
    _, made = app_capture
    at = _ml_tab_run(app_env, experimental, saved={"model": None, "features": list(FEATURES), "report": report})
    assert any("could not be read" in e.value for e in at.error)
    assert at.checkbox(key="use_ml").disabled
    assert not any("independently verified" in s.value for s in at.success)
    assert all((d["bundle"], d["use_ml"], d["ml_status"]) == (None, False, "off") for d in made)
    _paper_traders(made, experimental)


@pytest.mark.parametrize("experimental", [False, True])
def test_app_rejects_a_non_dict_report_that_reaches_the_tab(app_env, app_capture, monkeypatch, experimental):  # noqa: F811
    """A loader that does not raise (here: replaced) but hands over a non-dict report: unusable, never used."""
    _, made = app_capture
    b = bundle(True, model=sklearn_model(FEATURES))
    b["report"] = ["useful", True]
    at = _ml_tab_run(app_env, experimental, loader=lambda path=None: b, monkeypatch=monkeypatch)
    assert any("unusable" in e.value for e in at.error)
    assert at.checkbox(key="use_ml").disabled
    assert all((d["bundle"], d["use_ml"]) == (None, False) for d in made)
    _paper_traders(made, experimental)


@pytest.mark.parametrize("experimental", [False, True])
@pytest.mark.parametrize("case", ["no_display_fields", "useful_without_evidence", "invalid_field_types"])
def test_app_handles_incomplete_or_invalid_reports(app_env, app_capture, experimental, case):  # noqa: F811
    _, made = app_capture
    saved = {"no_display_fields": report_only(False),
             "useful_without_evidence": report_only(True),
             "invalid_field_types": report_only(True, validation_auc="0.9", validation_expectancy_r_accepted=float("nan"),
                                                validation_expectancy_r_all=None, trained_at=12345)}[case]
    at = _ml_tab_run(app_env, experimental, saved=saved)
    tab_text = [w.value for w in at.warning]
    assert any("NOT validated" in w and "n/a" in w for w in tab_text), tab_text
    assert not any("independently verified" in s.value for s in at.success)
    if saved["report"]["useful"] is True:
        assert any("claims useful=True" in w and "NOT validated" in w for w in tab_text)
    paper = _paper_traders(made, experimental)
    assert all(d["bundle"] is None for d in made if d["mode"] == APPROVED)   # never in the validated account
    if experimental:   # structurally usable: allowed only here, labelled unvalidated
        assert not at.checkbox(key="use_ml").disabled
        assert all(d["use_ml"] and d["ml_status"] == "unvalidated" for d in paper)
        assert any("NOT validated" in w for w in tab_text)
    else:
        assert at.checkbox(key="use_ml").disabled
        assert all((d["use_ml"], d["ml_status"]) == (False, "off") for d in paper)


def test_app_shows_a_screening_pass_as_self_reported_and_not_validated(app_env, app_capture):  # noqa: F811
    """v6: a report that passes the screening thresholds with its own figures is shown as exactly that."""
    _, made = app_capture
    at = _ml_tab_run(app_env, False, saved=substantiated())
    warnings = [w.value for w in at.warning]
    assert not any("independently verified" in s.value for s in at.success)
    assert any("NOT validated" in w and "0.610" in w for w in warnings), warnings
    assert any("passed the ML screening thresholds" in w and "self-reported" in w
               and "not evidence of a profitable strategy" in w for w in warnings), warnings
    assert at.checkbox(key="use_ml").disabled
    assert all((d["use_ml"], d["ml_status"], d["bundle"]) == (False, "off", None) for d in _paper_traders(made, False))


def test_app_still_shows_and_uses_an_independently_verified_model(app_env, app_capture, verify):  # noqa: F811
    _, made = app_capture
    b = substantiated()
    verify(b, by_report=True)                    # matched again after the pickle round trip by its equal report
    at = _ml_tab_run(app_env, False, saved=b)
    assert any("independently verified" in s.value and "0.610" in s.value for s in at.success)
    assert not at.checkbox(key="use_ml").disabled
    assert all(d["use_ml"] and d["ml_status"] == "validated" for d in _paper_traders(made, False))


# ================================================================== v5: useful=True must pass core.ml_filter.edge_check()
# ChatGPT review of v4: presence and finiteness were checked, but not the training acceptance thresholds.
# Base report (substantiated()): AUC 0.61, 40 accepted trades, +0.21R accepted, +0.04R all signals: passes.
def _with(**over):
    b = substantiated()
    for k, v in over.items():
        if v is _DEL:
            del b["report"][k]
        else:
            b["report"][k] = v
    return b


_DEL = object()
AUC, TRADES, ACC, ALL = ("validation_auc", "validation_accepted_trades", "validation_expectancy_r_accepted",
                         "validation_expectancy_r_all")
EVIDENCE_CASES = {
    # name: (overrides, validated?)
    "genuine_report": ({}, True),
    "missing_auc": ({AUC: _DEL}, False),
    "missing_accepted_expectancy": ({ACC: _DEL}, False),
    "missing_all_expectancy": ({ALL: _DEL}, False),
    "missing_accepted_trades": ({TRADES: _DEL}, False),
    # thresholds and boundaries (edge_check: auc >= 0.55, trades >= 10, acc > 0, acc > all)
    "auc_exactly_0.55": ({AUC: 0.55}, True),
    "auc_just_below_0.55": ({AUC: 0.5499}, False),
    "auc_0.50": ({AUC: 0.50}, False),
    "trades_exactly_10": ({TRADES: 10}, True),
    "trades_9": ({TRADES: 9}, False),
    "trades_0": ({TRADES: 0}, False),
    "accepted_expectancy_zero": ({ACC: 0.0, ALL: -0.10}, False),
    "accepted_expectancy_just_above_zero": ({ACC: 1e-9, ALL: -0.10}, True),
    "accepted_expectancy_negative": ({ACC: -0.05, ALL: -0.20}, False),
    "accepted_equals_all": ({ACC: 0.10, ALL: 0.10}, False),
    "accepted_below_all": ({ACC: 0.05, ALL: 0.10}, False),
    "accepted_just_above_all": ({ACC: 0.1000001, ALL: 0.10}, True),
    # booleans masquerading as numbers
    "auc_bool": ({AUC: True}, False),
    "accepted_expectancy_bool": ({ACC: True}, False),
    "all_expectancy_bool": ({ALL: False}, False),
    "trades_bool_true": ({TRADES: True}, False),
    "trades_numpy_bool": ({TRADES: np.bool_(True)}, False),
    # strings
    "auc_string": ({AUC: "0.61"}, False),
    "accepted_expectancy_string": ({ACC: "0.21"}, False),
    "all_expectancy_string": ({ALL: "0.04"}, False),
    "trades_string": ({TRADES: "40"}, False),
    # NaN and infinities
    "auc_nan": ({AUC: float("nan")}, False),
    "auc_inf": ({AUC: float("inf")}, False),
    "accepted_expectancy_inf": ({ACC: float("inf")}, False),
    "accepted_expectancy_nan": ({ACC: float("nan")}, False),
    "all_expectancy_minus_inf": ({ALL: float("-inf")}, False),
    "all_expectancy_nan": ({ALL: float("nan")}, False),
    # accepted-trade count types
    "trades_float_integral": ({TRADES: 40.0}, False),
    "trades_float_nan": ({TRADES: float("nan")}, False),
    "trades_negative": ({TRADES: -1}, False),
    "trades_none": ({TRADES: None}, False),
    "trades_list": ({TRADES: [40]}, False),
    "trades_numpy_float": ({TRADES: np.float64(40)}, False),
    "trades_numpy_int64": ({TRADES: np.int64(40)}, True),
    "trades_numpy_int32_at_boundary": ({TRADES: np.int32(10)}, True),
    # legitimate numpy numeric scalars
    "numpy_float_rates": ({AUC: np.float64(0.61), ACC: np.float32(0.21), ALL: np.float64(0.04)}, True),
    "numpy_int_all_expectancy": ({ALL: np.int64(0)}, True),
}


# v6 (overflow and range review): unrepresentable, out-of-range and exotic values, and very large finite ones.
_F64_MAX = np.finfo(np.float64).max
EVIDENCE_CASES.update({
    "auc_huge_int": ({AUC: 10 ** 400}, False),                  # float() raises OverflowError: must not escape
    "auc_huge_negative_int": ({AUC: -10 ** 400}, False),
    "accepted_expectancy_huge_int": ({ACC: 10 ** 400}, False),
    "all_expectancy_huge_negative_int": ({ALL: -10 ** 400}, False),
    "trades_huge_negative_int": ({TRADES: -10 ** 400}, False),
    "trades_huge_int": ({TRADES: 10 ** 400}, True),              # a genuine non-negative integer
    "trades_uint64_max": ({TRADES: np.uint64(2 ** 64 - 1)}, True),
    "auc_above_one": ({AUC: 1.0000001}, False),                 # an AUC is a probability
    "auc_negative": ({AUC: -0.1}, False),
    "auc_float64_max": ({AUC: np.float64(_F64_MAX)}, False),
    "auc_python_int_one": ({AUC: 1}, True),
    "accepted_expectancy_float64_max": ({ACC: np.float64(_F64_MAX)}, True),   # very large but finite
    "all_expectancy_float64_lowest": ({ALL: np.float64(-_F64_MAX)}, True),
    "accepted_expectancy_float32_max": ({ACC: np.float32(np.finfo(np.float32).max)}, True),
    "accepted_expectancy_python_1e308": ({ACC: 1e308}, True),
    "auc_longdouble": ({AUC: np.longdouble(0.61)}, True),
    "auc_numpy_nan": ({AUC: np.float64("nan")}, False),
    "accepted_expectancy_numpy_inf": ({ACC: np.float32("inf")}, False),
    "all_expectancy_numpy_minus_inf": ({ALL: np.float64("-inf")}, False),
    "accepted_expectancy_none": ({ACC: None}, False),
    "all_expectancy_bytes": ({ALL: b"0.04"}, False),
    "trades_numpy_string": ({TRADES: np.str_("40")}, False),
    "trades_complex": ({TRADES: 40 + 0j}, False),
    "auc_complex": ({AUC: 0.6 + 0j}, False),
})


def _well_typed(r):
    """The test's own, independent statement of well-typed evidence (not the production helper)."""
    def real(v):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
            return False
        try:
            return bool(np.isfinite(float(v)))
        except OverflowError:
            return False
    return (all(k in r for k in (AUC, TRADES, ACC, ALL)) and all(real(r[k]) for k in (AUC, ACC, ALL))
            and isinstance(r[TRADES], (int, np.integer)) and not isinstance(r[TRADES], (bool, np.bool_))
            and r[TRADES] >= 0 and 0 <= float(r[AUC]) <= 1)


@pytest.mark.parametrize("case", list(EVIDENCE_CASES))
def test_useful_true_requires_evidence_that_passes_edge_check(verify, case):
    over, passes = EVIDENCE_CASES[case]
    b = _with(**over)
    assert ml_bundle_problem(b) is None                         # every case is a structurally usable model
    problem = ml_evidence_problem(b["report"])                  # never raises, whatever the value
    assert (problem is None) == passes, problem
    if not passes:
        assert isinstance(problem, str) and problem             # a clear reason is always given
    assert ml_bundle_status(b) == "unvalidated"                 # v6: a screening pass alone never validates
    verify(b)                                                   # with (simulated) independent verification ...
    assert ml_bundle_status(b) == ("validated" if passes else "unvalidated")   # ... the screening rule still applies
    r = b["report"]
    if _well_typed(r):
        # well-typed evidence: the decision is exactly core.ml_filter.edge_check's (unchanged production rule)
        assert passes == ml_filter.edge_check(float(r[AUC]), int(r[TRADES]), float(r[ACC]), float(r[ALL]))


def test_rejection_reasons_name_the_failed_rule():
    assert "validation_auc 0.5499 < 0.55" in ml_evidence_problem(_with(**{AUC: 0.5499})["report"])
    assert "validation_accepted_trades 9 < 10" in ml_evidence_problem(_with(**{TRADES: 9})["report"])
    assert "is not above 0" in ml_evidence_problem(_with(**{ACC: 0.0, ALL: -0.1})["report"])
    assert "is not above validation_expectancy_r_all" in ml_evidence_problem(_with(**{ACC: 0.1, ALL: 0.1})["report"])
    assert "missing: validation_accepted_trades" in ml_evidence_problem(_with(**{TRADES: _DEL})["report"])
    assert "must be a non-negative integer" in ml_evidence_problem(_with(**{TRADES: 40.0})["report"])
    assert "validation_auc" in ml_evidence_problem(_with(**{AUC: "0.61"})["report"])


def test_useful_false_is_never_validated_whatever_its_evidence(verify):
    passing = substantiated()
    verify(passing)                                             # even if it were independently verified
    passing["report"]["useful"] = False                         # explicitly unsuccessful, even with passing figures
    assert ml_bundle_status(passing) == "unvalidated"
    assert ml_bundle_status(report_only(False)) == "unvalidated"   # missing evidence does not turn it into success
    for useful in (None, "true", 1, np.bool_(True)):
        passing["report"]["useful"] = useful
        assert ml_bundle_status(passing) == "unvalidated", useful


INVALID_CLAIMS = ["auc_0.50", "trades_9", "accepted_equals_all", "missing_accepted_trades", "trades_bool_true",
                  "auc_string", "accepted_expectancy_nan", "trades_float_integral"]


@pytest.mark.parametrize("case", INVALID_CLAIMS)
def test_approved_account_refuses_a_claim_its_evidence_does_not_support(verify, tmp_path, case):
    b = _with(**EVIDENCE_CASES[case][0])
    verify(b)                                                   # refused even if it were independently verified
    d = resolve_ml_bundle(APPROVED, True, lambda: b)
    assert (d.bundle, d.use_ml, d.status) == (None, False, "off")
    assert "claims useful=True" in d.reason
    for use_ml in (True, False):                                # never handed to the validated account at all
        with pytest.raises(MLNotApproved):
            PaperTrader(_settings(tmp_path, APPROVED, use_ml), str(tmp_path), data_fn=lambda *a: None, ml_bundle=b)


@pytest.mark.parametrize("case", INVALID_CLAIMS)
def test_experimental_account_never_presents_invalid_evidence_as_validated(tmp_path, case):
    b = _with(**EVIDENCE_CASES[case][0])
    d = resolve_ml_bundle(EXPERIMENTAL, True, lambda: b)
    assert d.status == "unvalidated" and d.status != "validated" and "NOT validated" in d.reason
    t = PaperTrader(_settings(tmp_path, EXPERIMENTAL), str(tmp_path), data_fn=lambda *a: None, ml_bundle=b)
    assert t.ml_status == "unvalidated" and t.metrics()["ml_filter"] == "unvalidated"


def test_experimental_decisions_label_an_unsupported_claim_unvalidated(tmp_path):
    """Through the trader's real decision path: ML decisions from a below-threshold useful=True report carry
    ml_validated=False."""
    b = _with(**{AUC: 0.50})
    b["model"] = sklearn_model(FEATURES, p_positive=0.03)       # low probabilities: entries are filtered
    m = Market()
    s = _settings(tmp_path, EXPERIMENTAL)
    s.interval, s.lookback = "5m", 400
    s.risk = RiskLimits(kill_switch_file=str(tmp_path / "KS"), max_drawdown_pct=0.5, max_daily_loss_pct=0.5,
                        max_cost_to_risk=10.0)
    t = PaperTrader(s, str(tmp_path), data_fn=m.klines, price_fn=m.price, now_fn=m.now, ml_bundle=b)
    used = actions(run(t, m, 600, ["SYN"]), "SYN", "FILTERED")
    assert used and all(d["ml_validated"] is False for d in used)


def test_valid_report_still_works_through_the_approved_account(verify, tmp_path):
    b = substantiated()
    verify(b)                                                   # v6: only once independently verified
    d = resolve_ml_bundle(APPROVED, True, lambda: b)
    assert (d.bundle is b, d.use_ml, d.status) == (True, True, "validated")
    s = _settings(tmp_path, APPROVED)
    t = PaperTrader(s, str(tmp_path), data_fn=lambda *a: None, ml_bundle=b)
    assert s.use_ml is True and t.ml_status == "validated" and t.metrics()["ml_filter"] == "validated"


@pytest.mark.parametrize("case,verified,use_ml,status", [
    ("genuine_report", True, True, "validated"), ("genuine_report", False, False, "off"),
    ("auc_0.50", True, False, "off"), ("missing_accepted_trades", True, False, "off"),
    ("auc_huge_int", True, False, "off")])
def test_run_paper_approved_account_applies_the_evidence_rule(verify, runner_capture, monkeypatch, case, verified,
                                                              use_ml, status):
    run_paper, made = runner_capture
    b = _with(**EVIDENCE_CASES[case][0])
    if verified:
        verify(b)
    monkeypatch.setattr(run_paper, "load_bundle", lambda path: b)
    assert run_paper.main(["--pairs", "BTCUSDT", "--steps", "1", "--every", "0"]) == 0
    got = made[0]
    assert (got["use_ml"], got["ml_status"], got["bundle"] is b) == (use_ml, status, use_ml)


@pytest.mark.parametrize("experimental", [False, True])
def test_app_shows_a_below_threshold_claim_as_not_validated(app_env, app_capture, experimental):  # noqa: F811
    _, made = app_capture
    at = _ml_tab_run(app_env, experimental, saved=_with(**{AUC: 0.50}))
    warnings = [w.value for w in at.warning]
    assert not any("independently verified" in s.value for s in at.success)
    assert any("claims useful=True" in w and "edge_check" in w and "NOT validated" in w for w in warnings)
    assert all(d["bundle"] is None for d in made if d["mode"] == APPROVED)
    paper = _paper_traders(made, experimental)
    if experimental:
        assert not at.checkbox(key="use_ml").disabled
        assert all(d["ml_status"] == "unvalidated" for d in paper)
    else:
        assert at.checkbox(key="use_ml").disabled
        assert all((d["use_ml"], d["ml_status"]) == (False, "off") for d in paper)


# ================================================================== v6: overflow, fail-closed checks, honest evidence levels
# Review of v5: float() of a huge Python int raised OverflowError out of the approval path; the threshold explanation
# read edge_check's signature with a KeyError risk; and a report's own figures were treated as validation.
OVERFLOW_CASES = ["auc_huge_int", "auc_huge_negative_int", "accepted_expectancy_huge_int",
                  "all_expectancy_huge_negative_int", "trades_huge_negative_int", "auc_float64_max"]


@pytest.mark.parametrize("case", OVERFLOW_CASES)
def test_unrepresentable_evidence_fails_closed_on_every_path(verify, tmp_path, case):
    b = _with(**EVIDENCE_CASES[case][0])
    verify(b)                                                   # refused even if it were independently verified
    assert ml_bundle_status(b) == "unvalidated"
    assert "invalid" in ml_evidence_problem(b["report"]) and ml_evidence_summary(b)
    d = resolve_ml_bundle(APPROVED, True, lambda: b)
    assert (d.bundle, d.use_ml, d.status) == (None, False, "off")
    for use_ml in (True, False):
        with pytest.raises(MLNotApproved):
            PaperTrader(_settings(tmp_path, APPROVED, use_ml), str(tmp_path), data_fn=lambda *a: None, ml_bundle=b)
    d = resolve_ml_bundle(EXPERIMENTAL, True, lambda: b)
    assert (d.bundle is b, d.status) == (True, "unvalidated")
    t = PaperTrader(_settings(tmp_path, EXPERIMENTAL), str(tmp_path / "x"), data_fn=lambda *a: None, ml_bundle=b)
    assert t.ml_status == "unvalidated" and t.metrics()["ml_filter"] == "unvalidated"


@pytest.mark.parametrize("experimental", [False, True])
def test_app_survives_and_refuses_unrepresentable_evidence(app_env, app_capture, experimental):  # noqa: F811
    _, made = app_capture
    at = _ml_tab_run(app_env, experimental, saved=_with(**{AUC: 10 ** 400, ACC: -10 ** 400}))
    warnings = [w.value for w in at.warning]
    assert any("NOT validated" in w and "invalid" in w for w in warnings), warnings
    assert not any("independently verified" in s.value for s in at.success)
    assert all(d["bundle"] is None for d in made if d["mode"] == APPROVED)
    paper = _paper_traders(made, experimental)
    assert all(d["ml_status"] != "validated" for d in paper)


class ExplodingFloat(float):
    def __float__(self):
        raise RuntimeError("conversion exploded")


class ExplodingReport(dict):
    def __contains__(self, key):
        raise RuntimeError("lookup exploded")


def test_exceptions_inside_the_evidence_check_never_escape(verify, tmp_path):
    for b in (_with(**{AUC: ExplodingFloat(0.61)}), _with(**{ACC: ExplodingFloat(0.21)})):
        verify(b)
        assert "could not be checked" in ml_evidence_problem(b["report"])
        assert ml_bundle_status(b) == "unvalidated"
        assert resolve_ml_bundle(APPROVED, True, lambda: b).status == "off"
        assert resolve_ml_bundle(EXPERIMENTAL, True, lambda: b).status == "unvalidated"
    b = substantiated()
    b["report"] = ExplodingReport(b["report"])
    verify(b)
    assert "could not be checked" in ml_evidence_problem(b["report"])
    assert ml_bundle_status(b) == "unvalidated"
    with pytest.raises(MLNotApproved):
        PaperTrader(_settings(tmp_path, APPROVED), str(tmp_path), data_fn=lambda *a: None, ml_bundle=b)


def test_edge_check_errors_and_signature_changes_fail_closed(verify, monkeypatch):
    b = substantiated()
    verify(b)
    assert ml_bundle_status(b) == "validated"                   # the baseline: verified and passing

    def boom(*a, **k):
        raise ZeroDivisionError("edge_check broke")
    monkeypatch.setattr(ml_filter, "edge_check", boom)
    assert "raised ZeroDivisionError" in ml_evidence_problem(b["report"])
    assert ml_bundle_status(b) == "unvalidated"

    failing = _with(**{AUC: 0.50})["report"]
    for changed, expected in (
            (lambda auc, trades, acc, all_: False, "could not be read"),                 # no threshold parameters
            (lambda auc, trades, acc, all_, min_auc="0.55", min_trades=None: False, "could not be read"),  # unusable
            (lambda auc, trades, acc, all_, *, min_auc, min_trades: False, "raised TypeError"),  # cannot be called
            (max, "could not be read")):                                                  # no readable signature
        monkeypatch.setattr(ml_filter, "edge_check", changed)
        problem = ml_evidence_problem(failing)
        assert expected in problem and "KeyError" not in problem, problem
        assert ml_bundle_status(b) == "unvalidated"

    for truthy in (1, "yes", np.bool_(True), [True]):           # only the bool True counts as a pass
        monkeypatch.setattr(ml_filter, "edge_check", lambda *a, _v=truthy, **k: _v)
        assert ml_evidence_problem(b["report"]) is not None and ml_bundle_status(b) == "unvalidated"


def test_evidence_summary_names_each_level(verify):
    assert ml_evidence_summary(None) == "no saved model"
    assert ml_evidence_summary(bundle(model=None)).startswith("unusable")
    assert "does not pass the ML screening thresholds" in ml_evidence_summary(fake_bundle(False))
    assert "claims useful=True, but" in ml_evidence_summary(_with(**{AUC: 0.50}))
    level = ml_evidence_summary(substantiated())
    assert "passed the ML screening thresholds" in level and "self-reported" in level
    assert "not evidence of a profitable strategy" in level
    b = substantiated()
    verify(b)
    assert ml_evidence_summary(b) == "independently verified"


def test_no_bundle_is_independently_verified_without_a_verifier(tmp_path):
    """Fail closed: no verifier exists, so a report's own passing figures never reach the approved account."""
    for b in (USEFUL, substantiated(), _with(), bundle(model=sklearn_model(FEATURES))):
        assert ml_evidence_problem(b["report"]) is None         # each passes the screening thresholds ...
        assert ml_independent_verification_problem(b)           # ... but is not independently verified
        assert ml_bundle_status(b) == "unvalidated"
        d = resolve_ml_bundle(APPROVED, True, lambda: b)
        assert (d.bundle, d.use_ml, d.status) == (None, False, "off") and "self-reported" in d.reason
        for use_ml in (True, False):
            with pytest.raises(MLNotApproved, match="not independently verified"):
                PaperTrader(_settings(tmp_path, APPROVED, use_ml), str(tmp_path), data_fn=lambda *a: None,
                            ml_bundle=b)
        d = resolve_ml_bundle(EXPERIMENTAL, True, lambda: b)
        assert d.status == "unvalidated" and "not evidence of a profitable strategy" in d.reason


def test_live_trading_still_locked():
    assert LIVE_TRADING_LOCKED is True
