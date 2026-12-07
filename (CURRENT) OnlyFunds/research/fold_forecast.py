"""I3: out-of-fold forecasts on the I2 feature and label contract (RESEARCH ONLY, offline, synthetic data only).

Produces a replayable set of out-of-fold forecasts that a later batch (I4, a learned combiner) can verify and
train on chronologically. It registers nothing, reads no real data, places no orders and holds no state: the only
file access is ``write`` / ``read`` of an artifact at a path the caller gives. ``run`` refuses any data role other
than ``SYNTHETIC``.

**Fold plan** (``fold_plan``)
- An explicit ordered list of named test windows ``[test_start, test_end)`` in UTC, half-open and disjoint
  (touching is allowed). Refused: duplicate names, empty windows, windows out of order, overlapping windows.
- A row belongs to the fold whose window holds its **decision time**, the close of its bar (the contract's
  ``decision_time = bar_open + interval``). The 31 December daily bar is decided at 1 January 00:00 UTC and so
  belongs to the fold that starts on 1 January.

**Training** (past-only, expanding)
- Features and labels are built once from the same validated bars and only then sliced (``select``); every join
  goes through the contract's ``aligned``, which refuses different inputs.
- A row is admitted to a fold's training set only if its target is present, its true label end is strictly
  before ``test_start - EMBARGO`` (``train_eligible``; five days, daily bars) and all its features are present.
  Every other earlier row is counted under an explicit reason.
- Labels: the contract default (20-bar horizon, complete windows only).
- The scaler and the estimator are fitted inside each fold on the admitted rows, in ``(decision_time, symbol)``
  order. A fold with fewer than ``MIN_TRAIN_ROWS`` admitted rows, or a classifier with one class, is **refused**
  and gives no forecast.

**Models** (``DEFAULT_MODELS``): a fixed ridge on ``fwd_ret`` and a fixed logistic model on ``y_up`` (its output
is the raw, uncalibrated model probability). No model selection, weighting, calibration or execution.

**Forecasts**
- One row per model and test-window feature row: ``FORECAST``, ``FEATURE_INCOMPLETE`` (a feature is missing; no
  default value is ever substituted) or ``FOLD_REFUSED:<reason>``. A held-out row is forecast whether or not its
  label has matured.
- A forecast is a function of that row's features and the fold's fitted parameters only, computed row by row, so
  it does not depend on which other rows are predicted with it.
- Times: ``decision_time`` (bar close) and ``feature_available_at`` come from the contract.
  ``forecast_available_at`` is **assigned by the simulation** as the decision time (zero latency; nothing is
  measured). **Execution:** a daily bar's close has the same timestamp as the next bar's open. This artifact
  grants no simulated fill at that or any other time; a replay that trades needs its own explicit, tested
  availability and fill rule. ``known_strictly_before`` gives the forecasts published strictly before a time.
- Label coverage (which forecasts have a matured label for evaluation) is reported apart from forecast coverage,
  and the labels are stored apart from the forecasts.

**Identities**
- ``spec_sha256``: plan, models, feature set, label spec, embargo, minimum rows, prediction rule, versions of the
  contract and of this artifact format.
- ``values_sha256``: the forecast rows only. It holds no run timestamp and no input fingerprint, so equal forecasts
  give an equal hash when bars are added after the last fold.
- Inputs: the contract's full fingerprint of every symbol (the traded symbol and every symbol behind the market
  features), and per fold a point-in-time fingerprint of each symbol's bars that closed before ``test_end``,
  which does not change when later bars are added or altered.
- Per fold and model: hashes of the training keys, the training matrix, the fitted transform and the fitted model.
- ``sha256``: seal over the whole artifact. ``verify`` re-checks everything recorded; ``replay`` re-runs the
  recorded specification on bars and requires the same point-in-time inputs and the same forecasts.

**Evidence class:** synthetic, research only. These rows are simulated on generated bars; they are never forward
observations and support no performance claim.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import platform
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import feature_contract as FC  # noqa: E402

ARTIFACT_VERSION = "of2.i3.fold_forecasts.v1"
PREDICTION_RULE = "row_local_linear.v1"
SYNTHETIC = "SYNTHETIC"
DAILY = "1 days 00:00:00"
EMBARGO = pd.Timedelta(days=5)                       # the existing daily embargo (ml_lab.EMBARGO_DAYS)
MIN_TRAIN_ROWS = 50                                  # ml_lab.MIN_TRAIN_ROWS
LABEL_SPEC = FC.LabelSpec()                          # 20-bar horizon, complete windows only
FORECAST, FEATURE_INCOMPLETE, FOLD_REFUSED = "FORECAST", "FEATURE_INCOMPLETE", "FOLD_REFUSED"
FITTED, REFUSED = "FITTED", "REFUSED"
INSUFFICIENT_TRAINING, ONE_CLASS = "INSUFFICIENT_TRAINING", "ONE_CLASS"
ADMITTED, TARGET_MISSING, NOT_BEFORE_CUT = "ADMITTED", "TARGET_MISSING", "LABEL_END_NOT_BEFORE_EMBARGO_CUT"
AVAILABILITY_RULE = "SIMULATED_AT_DECISION_TIME"
FORECAST_COLUMNS = ("model_id", "target", "fold", "symbol", "decision_time", "status", "forecast",
                    "feature_input_last_open", "feature_available_at", "forecast_available_at")
VALUE_COLUMNS = ("model_id", "target", "fold", "symbol", "decision_time", "status", "forecast",
                 "feature_available_at", "forecast_available_at")
LABEL_COLUMNS = ("model_id", "symbol", "decision_time", "label_status", "label_end", "label_value")
EVIDENCE = {"class": "SYNTHETIC_RESEARCH_ONLY", "data_role": SYNTHETIC, "eligible_forward_observation": False,
            "note": "Simulated out-of-fold forecasts on generated bars. Pipeline mechanics only: not a forward "
                    "observation and not evidence of performance."}
EXECUTION = {"grants_simulated_fill": False, "fill_rule": None,
             "note": "A forecast decided at a daily bar's close has the same timestamp as the next bar's open. "
                     "This artifact assigns no fill at that or any other time; a replay that trades needs its own "
                     "explicit, tested availability and fill rule."}


class ForecastError(FC.ContractError):
    """A plan, input, model or artifact this module refuses. ``code`` is stable and machine-readable."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _iso(ts) -> Optional[str]:
    return None if pd.isna(ts) else pd.Timestamp(ts).tz_convert("UTC").isoformat()


def _utc(ts) -> pd.Timestamp:
    try:
        t = pd.Timestamp(ts)
    except (ValueError, TypeError) as e:
        raise ForecastError("BAD_TIME", f"{ts!r}: {e}") from None
    if pd.isna(t):
        raise ForecastError("BAD_TIME", repr(ts))
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _array_sha(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a, dtype=np.float64)
        h.update(_canonical(list(a.shape)))
        h.update(a.tobytes())
    return h.hexdigest()


def _source_sha(obj) -> str:
    return _sha(inspect.getsource(obj).replace("\r\n", "\n").encode("utf-8"))


# ---------------------------------------------------------------------------------------------- fold plan
@dataclass(frozen=True)
class Fold:
    name: str
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def describe(self) -> Dict[str, str]:
        return {"name": self.name, "test_start": _iso(self.test_start), "test_end": _iso(self.test_end)}


def fold_plan(folds: Sequence) -> Tuple[Fold, ...]:
    """Ordered, disjoint, half-open UTC test windows from ``(name, test_start, test_end)`` triples (or mappings
    with those keys). Times without a zone are read as UTC."""
    out: List[Fold] = []
    for item in folds:
        if isinstance(item, Fold):
            item = (item.name, item.test_start, item.test_end)
        elif isinstance(item, Mapping):
            item = (item.get("name"), item.get("test_start"), item.get("test_end"))
        try:
            name, start, end = item
        except (TypeError, ValueError):
            raise ForecastError("BAD_FOLD", f"{item!r} is not (name, test_start, test_end)") from None
        if not (isinstance(name, str) and name):
            raise ForecastError("BAD_FOLD", f"fold name {name!r}")
        f = Fold(name, _utc(start), _utc(end))
        if f.test_start >= f.test_end:
            raise ForecastError("EMPTY_FOLD", f"{name}: {_iso(f.test_start)} is not before {_iso(f.test_end)}")
        if name in {x.name for x in out}:
            raise ForecastError("DUPLICATE_FOLD", name)
        if out and f.test_start < out[-1].test_start:
            raise ForecastError("FOLD_ORDER", f"{name} starts before {out[-1].name}")
        if out and f.test_start < out[-1].test_end:
            raise ForecastError("FOLD_OVERLAP", f"{name} starts at {_iso(f.test_start)}, before {out[-1].name} ends "
                                                f"at {_iso(out[-1].test_end)}")
        out.append(f)
    if not out:
        raise ForecastError("NO_FOLDS", "empty fold plan")
    return tuple(out)


# ---------------------------------------------------------------------------------------------- models
def make_ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def make_logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


@dataclass(frozen=True)
class ModelDef:
    model_id: str
    version: int
    kind: str                         # "regression": the forecast is the predicted target;
    target: str                       # "classification": the raw model probability that the target is 1
    make: Callable

    def describe(self) -> Dict[str, Any]:
        steps = [{"step": n, "class": type(s).__name__,
                  "params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else repr(v))
                             for k, v in sorted(s.get_params(deep=False).items())}}
                 for n, s in self.make().steps]
        return {"model_id": self.model_id, "version": self.version, "kind": self.kind, "target": self.target,
                "output": "predicted_target" if self.kind == "regression" else "raw_probability_uncalibrated",
                "steps": steps, "source_sha256": _source_sha(self.make)}


DEFAULT_MODELS: Tuple[ModelDef, ...] = (
    ModelDef("ridge_fwd_ret", 1, "regression", "fwd_ret", make_ridge),
    ModelDef("logit_y_up", 1, "classification", "y_up", make_logit),
)


def check_models(models: Sequence[ModelDef]) -> None:
    if not models:
        raise ForecastError("NO_MODELS", "empty model set")
    ids = [m.model_id for m in models]
    if len(set(ids)) != len(ids):
        raise ForecastError("DUPLICATE_MODEL", str(sorted({i for i in ids if ids.count(i) > 1})))
    for m in models:
        if m.kind not in ("regression", "classification"):
            raise ForecastError("BAD_MODEL", f"{m.model_id}: kind {m.kind!r}")
        if m.target not in FC.LABEL_COLUMNS:
            raise ForecastError("BAD_MODEL", f"{m.model_id}: unknown target {m.target!r}")
        if m.kind == "classification" and m.target == "fwd_ret":
            raise ForecastError("BAD_MODEL", f"{m.model_id}: a classifier needs a 0/1 target")


def _fitted(est) -> Dict[str, List[float]]:
    """The fitted scaler and linear model of a (StandardScaler, linear estimator) pipeline, as plain numbers."""
    scaler, lin = est.steps[0][1], est.steps[-1][1]
    return {"mean": [float(v) for v in scaler.mean_], "scale": [float(v) for v in scaler.scale_],
            "coef": [float(v) for v in np.ravel(lin.coef_)], "intercept": float(np.ravel(lin.intercept_)[0])}


def predict_rows(kind: str, fitted: Mapping[str, Any], z: np.ndarray) -> np.ndarray:
    """Forecast each row from its own features and the fitted parameters only (row by row, so a row's forecast is
    the same whichever rows are predicted with it). ``z``: complete feature rows, in feature order."""
    z = np.ascontiguousarray(z, dtype=np.float64)
    terms = ((z - np.asarray(fitted["mean"])) / np.asarray(fitted["scale"])) * np.asarray(fitted["coef"])
    d = np.array([math.fsum(row) for row in terms.tolist()], dtype=np.float64) + float(fitted["intercept"])
    if kind == "regression":
        return d
    return np.array([1.0 / (1.0 + math.exp(-v)) if v >= 0 else math.exp(v) / (1.0 + math.exp(v)) for v in d.tolist()],
                    dtype=np.float64)


# ---------------------------------------------------------------------------------------------- inputs
def inputs_closed_before(bars: Mapping[str, FC.Bars], cut) -> Dict[str, Optional[str]]:
    """Per symbol, a fingerprint of its validated bars that closed strictly before ``cut`` (None when there is
    none). Unlike the contract's full fingerprint it does not change when later bars are added or altered."""
    cut, out = _utc(cut), {}
    for s in sorted(bars):
        b = bars[s]
        g = b.grid
        v = g[(g["Close"].notna() & (g.index + b.interval < cut)).to_numpy()]
        out[s] = None if v.empty else _sha(
            _canonical({"artifact": ARTIFACT_VERSION, "symbol": s, "interval": str(b.interval),
                        "columns": list(g.columns)}) + v.index.asi8.tobytes() + v.to_numpy(np.float64).tobytes())
    return out


def software() -> Dict[str, str]:
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "fold_forecast_sha256": _source_sha(sys.modules[__name__]),
            "feature_contract_sha256": _source_sha(FC)}


# ---------------------------------------------------------------------------------------------- the run
def _specification(plan, models, defs, reference) -> Dict[str, Any]:
    return {"artifact": ARTIFACT_VERSION, "contract": FC.CONTRACT_VERSION, "interval": DAILY, "reference": reference,
            "feature_set_sha256": FC.feature_set_sha256(defs), "features": [d.name for d in defs],
            "label_spec_sha256": FC.label_spec_sha256(LABEL_SPEC), "label_spec": dict(LABEL_SPEC.__dict__),
            "embargo": str(EMBARGO), "min_train_rows": MIN_TRAIN_ROWS, "prediction_rule": PREDICTION_RULE,
            "forecast_availability_rule": AVAILABILITY_RULE, "plan": [f.describe() for f in plan],
            "models": [m.describe() for m in models]}


def _train_reasons(features: FC.FeatureFrame, labels: FC.LabelFrame, target: str, fold: Fold, cut, names) -> pd.Series:
    """Why each earlier row (decided before the fold) is or is not in the fold's training set."""
    lv = labels.values
    cand = lv[np.asarray(lv.index.get_level_values("decision_time") < fold.test_start)]
    has_target = cand[target].notna().to_numpy()
    before = (cand["label_end"].notna() & (cand["label_end"] < cut)).to_numpy()
    complete = features.values[names].notna().all(axis=1).reindex(cand.index, fill_value=False).to_numpy()
    missing = np.array([f"{TARGET_MISSING}:{s}" for s in cand["status"]], dtype=object)
    reason = np.where(~has_target, missing, np.where(~before, NOT_BEFORE_CUT,
                                                     np.where(~complete, FEATURE_INCOMPLETE, ADMITTED)))
    return pd.Series(reason, index=cand.index, dtype=object)


def _counts(values) -> Dict[str, int]:
    s = pd.Series(list(values), dtype=object)
    return {str(k): int(v) for k, v in sorted(s.value_counts().items())}


def run(bars: Mapping[str, FC.Bars], plan: Sequence, models: Sequence[ModelDef] = DEFAULT_MODELS,
        defs: Sequence[FC.FeatureDef] = FC.DEFAULT_FEATURES, reference: str = "BTCUSDT",
        data_role: Optional[str] = None, created_utc: Optional[str] = None) -> Dict[str, Any]:
    """Out-of-fold forecasts for every model and fold, as a sealed artifact (a plain, JSON-serialisable dict).
    ``data_role`` must be stated and must be ``SYNTHETIC``. ``created_utc`` is an optional label for the run; it
    is sealed with the artifact but is no part of the forecast identity."""
    if data_role != SYNTHETIC:
        raise ForecastError("DATA_ROLE_NOT_AUTHORISED", f"{data_role!r}: this batch runs on synthetic bars only; "
                                                        f"state data_role={SYNTHETIC!r}")
    plan = fold_plan(plan)
    check_models(models)
    features = FC.build_features(bars, defs, reference)
    if features.meta["interval"] != DAILY:
        raise ForecastError("INTERVAL_NOT_SUPPORTED", f"{features.meta['interval']}: the embargo is defined for "
                                                      f"daily bars")
    labels = FC.build_labels(bars, LABEL_SPEC)
    names = features.names
    data_last_close = max(b.grid.index[-1] + b.interval for b in bars.values())
    fold_records, forecast_rows, label_rows = [], [], []
    for k, fold in enumerate(plan):
        cut = fold.test_start - EMBARGO
        held = FC.select(features, FC.in_test_window(features, fold.test_start, fold.test_end))
        xt = held.values
        complete_t = xt[names].notna().all(axis=1).to_numpy()
        pit = inputs_closed_before(bars, fold.test_end)
        for m in models:
            # ---- training: earlier rows whose label was fully known before the embargo cut
            eligible = FC.train_eligible(labels, m.target, fold.test_start, EMBARGO)
            x, y, end = FC.aligned(features, FC.select(labels, eligible), m.target)
            keep = x.notna().all(axis=1).to_numpy()
            x, y, end = x[keep], y[keep], end[keep]              # in (decision_time, symbol) order
            reasons = _train_reasons(features, labels, m.target, fold, cut, names)
            admitted = reasons.index[(reasons == ADMITTED).to_numpy()]
            if not admitted.equals(x.index):
                raise ForecastError("INTERNAL_INCONSISTENCY", f"{fold.name}/{m.model_id}: training accounting")
            decided = x.index.get_level_values("decision_time")
            if len(x) and not ((end < cut).all() and (decided < fold.test_start).all()
                               and (decided.asi8 < pd.DatetimeIndex(end).asi8).all()):
                raise ForecastError("LEAKAGE", f"{fold.name}/{m.model_id}: a training row is not strictly earlier")
            xa, ya = x.to_numpy(np.float64), y.to_numpy(np.float64)
            train = {"candidates": int(len(reasons)), "admitted": int(len(x)),
                     "omitted": _counts(reasons[(reasons != ADMITTED).to_numpy()]),
                     "first_decision": _iso(decided.min()) if len(x) else None,
                     "last_decision": _iso(decided.max()) if len(x) else None,
                     "latest_label_end": _iso(end.max()) if len(x) else None,
                     "rows_by_symbol": _counts(x.index.get_level_values("symbol")),
                     "keys_sha256": _sha(_canonical([[_iso(t), s] for t, s in x.index])),
                     "matrix_sha256": _array_sha(xa, ya)}
            refusal = None
            if len(x) < MIN_TRAIN_ROWS:
                refusal = INSUFFICIENT_TRAINING
            elif m.kind == "classification":
                classes = sorted(set(ya.tolist()))
                if not set(classes) <= {0.0, 1.0}:
                    raise ForecastError("BAD_TARGET", f"{m.model_id}: {m.target} is not a 0/1 label")
                train["class_counts"] = {str(int(c)): int((ya == c).sum()) for c in classes}
                if len(classes) < 2:
                    refusal = ONE_CLASS
            fitted = None
            if refusal is None:
                est = m.make()
                est.fit(xa, ya if m.kind == "regression" else ya.astype(int))
                if m.kind == "classification" and list(est.steps[-1][1].classes_) != [0, 1]:
                    raise ForecastError("BAD_TARGET", f"{m.model_id}: classes {list(est.steps[-1][1].classes_)}")
                fitted = _fitted(est)
            # ---- held-out rows: forecast wherever the features are complete, whether or not a label has matured
            if fitted is None:
                status = np.full(len(xt), f"{FOLD_REFUSED}:{refusal}", dtype=object)
            else:
                status = np.where(complete_t, FORECAST, FEATURE_INCOMPLETE).astype(object)
            is_fc = status == FORECAST
            value = np.full(len(xt), np.nan)
            if is_fc.any():
                value[is_fc] = predict_rows(m.kind, fitted, xt.loc[is_fc, names].to_numpy(np.float64))
                if not np.isfinite(value[is_fc]).all():
                    raise ForecastError("NON_FINITE_FORECAST", f"{fold.name}/{m.model_id}")
            _, yt, endt = FC.aligned(held, labels, m.target)     # evaluation labels, kept apart from the forecasts
            if not yt.index.equals(xt.index):
                raise ForecastError("INTERNAL_INCONSISTENCY", f"{fold.name}/{m.model_id}: held-out label keys")
            lstat = labels.values.loc[xt.index, "status"]
            rows = []
            for i, (t, s) in enumerate(xt.index):
                late = xt["available_at"].iat[i]
                if is_fc[i] and (pd.isna(late) or late > t):
                    raise ForecastError("LOOKAHEAD", f"{fold.name}/{m.model_id}: features of {s} at {_iso(t)}")
                rows.append([m.model_id, m.target, fold.name, s, _iso(t), status[i],
                             float(value[i]) if is_fc[i] else None, _iso(xt["input_last_open"].iat[i]), _iso(late),
                             _iso(t) if is_fc[i] else None])
                label_rows.append([m.model_id, s, _iso(t), lstat.iat[i], _iso(endt.iat[i]),
                                   None if pd.isna(yt.iat[i]) else float(yt.iat[i])])
            forecast_rows += rows
            matured = yt.notna().to_numpy()
            fold_records.append({
                "fold": fold.name, "fold_index": k, "model_id": m.model_id, "target": m.target,
                "test_start": _iso(fold.test_start), "test_end": _iso(fold.test_end), "embargo_cut": _iso(cut),
                "test_window_complete": bool(data_last_close >= fold.test_end),
                "status": FITTED if fitted is not None else REFUSED, "refusal": refusal, "train": train,
                "fitted": fitted,
                "transform_sha256": None if fitted is None else _array_sha(fitted["mean"], fitted["scale"]),
                "model_sha256": None if fitted is None else _array_sha(fitted["coef"], [fitted["intercept"]]),
                "test": {"rows": int(len(xt)), "forecasts": int(is_fc.sum()),
                         "omitted": _counts(status[~is_fc])},
                "label_coverage": {"forecasts_with_label": int((is_fc & matured).sum()),
                                   "forecasts_without_label": _counts(lstat[is_fc & ~matured]),
                                   "rows_with_label": int(matured.sum())},
                "inputs_closed_before_test_end": pit,
                "forecast_sha256": _values_sha(rows)})
    forecast_rows.sort(key=lambda r: (r[0], r[4], r[3]))
    label_rows.sort(key=lambda r: (r[0], r[2], r[1]))
    keys = [(r[0], r[4], r[3]) for r in forecast_rows]
    if len(set(keys)) != len(keys):
        raise ForecastError("DUPLICATE_KEY", "a (model, decision time, symbol) was forecast more than once")
    spec = _specification(plan, models, defs, reference)
    body = {
        "artifact": ARTIFACT_VERSION, "evidence": dict(EVIDENCE), "execution": dict(EXECUTION),
        "times": {"decision_time": "bar close (bar_open + interval), from the contract",
                  "feature_available_at": "close of the latest bar the row's features consumed, from the contract",
                  "forecast_available_at": {"rule": AVAILABILITY_RULE, "simulated_latency": "0 days 00:00:00",
                                            "note": "assigned by the simulation; no compute or publication delay "
                                                    "was measured"}},
        "spec": spec, "spec_sha256": _sha(_canonical(spec)), "software": software(),
        "inputs": {"reference": reference,
                   "market_feature_symbols": sorted(bars) if any(d.scope == "market" for d in defs) else [],
                   "feature_inputs": {s: v["sha256"] for s, v in sorted(features.meta["inputs"].items())},
                   "label_inputs": {s: v["sha256"] for s, v in sorted(labels.meta["inputs"].items())},
                   "data_last_close": _iso(data_last_close)},
        "folds": fold_records,
        "forecasts": {"columns": list(FORECAST_COLUMNS), "rows": forecast_rows},
        "values_sha256": _values_sha(forecast_rows),
        "evaluation_labels": {"columns": list(LABEL_COLUMNS), "rows": label_rows},
        "labels_sha256": _sha(_canonical(label_rows)),
        "coverage": _coverage(fold_records),
        "run": {"created_utc": created_utc},
    }
    return {**body, "sha256": _sha(_canonical(body))}


def _values_sha(rows: Sequence[Sequence]) -> str:
    """Identity of forecast rows: keys, fold, status, value and the two availability times. No run timestamp and
    no input fingerprint."""
    pick = [FORECAST_COLUMNS.index(c) for c in VALUE_COLUMNS]
    ordered = sorted(([r[i] for i in pick] for r in rows), key=lambda r: (r[0], r[4], r[3]))
    return _sha(_canonical({"artifact": ARTIFACT_VERSION, "columns": list(VALUE_COLUMNS), "rows": ordered}))


def _coverage(fold_records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for r in fold_records:
        c = out.setdefault(r["model_id"], {"folds": 0, "folds_refused": {}, "test_rows": 0, "forecasts": 0,
                                           "omitted": {}, "forecasts_with_label": 0, "forecasts_without_label": {}})
        c["folds"] += 1
        if r["status"] == REFUSED:
            c["folds_refused"][r["refusal"]] = c["folds_refused"].get(r["refusal"], 0) + 1
        c["test_rows"] += r["test"]["rows"]
        c["forecasts"] += r["test"]["forecasts"]
        c["forecasts_with_label"] += r["label_coverage"]["forecasts_with_label"]
        for key, src in (("omitted", r["test"]["omitted"]),
                         ("forecasts_without_label", r["label_coverage"]["forecasts_without_label"])):
            for reason, n in src.items():
                c[key][reason] = c[key].get(reason, 0) + n
    return out


# ---------------------------------------------------------------------------------------------- verification
def _bad(detail: str) -> ForecastError:
    return ForecastError("ARTIFACT_INVALID", detail)


def verify(artifact: Mapping[str, Any]) -> Dict[str, Any]:
    """Re-check everything an artifact records about itself. Raises ``ARTIFACT_INVALID`` (or the code of the
    specific refusal, such as ``DUPLICATE_KEY`` or ``FOLD_OVERLAP``)."""
    try:
        return _verify(artifact)
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise _bad(f"malformed: {type(e).__name__}: {e}") from None


def _verify(artifact: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(artifact, Mapping) or artifact.get("artifact") != ARTIFACT_VERSION:
        raise _bad(f"not a {ARTIFACT_VERSION} artifact")
    body = {k: v for k, v in artifact.items() if k != "sha256"}
    try:
        seal = _sha(_canonical(body))
    except (TypeError, ValueError) as e:
        raise _bad(f"not canonical: {e}") from None
    if artifact.get("sha256") != seal:
        raise _bad("the seal does not match the content")
    if artifact["evidence"] != EVIDENCE or artifact["execution"] != EXECUTION:
        raise _bad("evidence class or execution statement altered")
    spec = artifact["spec"]
    if artifact["spec_sha256"] != _sha(_canonical(spec)) or spec.get("artifact") != ARTIFACT_VERSION:
        raise _bad("specification hash")
    plan = {f.name: f for f in fold_plan(spec["plan"])}
    model_target = {m["model_id"]: m["target"] for m in spec["models"]}
    if len(model_target) != len(spec["models"]):
        raise _bad("duplicate model ids")
    fc, lb = artifact["forecasts"], artifact["evaluation_labels"]
    if fc["columns"] != list(FORECAST_COLUMNS) or lb["columns"] != list(LABEL_COLUMNS):
        raise _bad("columns")
    rows = fc["rows"]
    if artifact["values_sha256"] != _values_sha(rows) or artifact["labels_sha256"] != _sha(_canonical(lb["rows"])):
        raise _bad("forecast or label hash")
    keys = [(r[0], r[4], r[3]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ForecastError("DUPLICATE_KEY", "a (model, decision time, symbol) appears more than once")
    if keys != [(r[0], r[2], r[1]) for r in lb["rows"]]:
        raise _bad("forecast and label keys differ")
    by_fold: Dict[Tuple[str, str], List] = {}
    for r in rows:
        if len(r) != len(FORECAST_COLUMNS):
            raise _bad("a forecast row has the wrong number of fields")
        model_id, target, fold, _, decision, status, value, _, feat_at, fc_at = r
        if model_target.get(model_id) != target or fold not in plan:
            raise _bad(f"row of unknown model or fold: {r[:5]}")
        t = _utc(decision)
        if not plan[fold].test_start <= t < plan[fold].test_end:
            raise _bad(f"{decision} is outside fold {fold}")
        if status == FORECAST:
            if not (isinstance(value, float) and math.isfinite(value)) or fc_at != decision or feat_at is None \
                    or _utc(feat_at) > t:
                raise _bad(f"forecast row {r[:5]}")
        elif value is not None or fc_at is not None:
            raise _bad(f"a row without a forecast carries one: {r[:5]}")
        by_fold.setdefault((fold, model_id), []).append(r)
    records = {(r["fold"], r["model_id"]): r for r in artifact["folds"]}
    if len(records) != len(artifact["folds"]) or set(records) != {(f, m) for f in plan for m in model_target}:
        raise _bad("fold records do not cover every fold and model exactly once")
    for key, r in records.items():
        mine = by_fold.get(key, [])
        made = [x for x in mine if x[5] == FORECAST]
        if r["forecast_sha256"] != _values_sha(mine) or r["test"]["rows"] != len(mine) \
                or r["test"]["forecasts"] != len(made):
            raise _bad(f"{key}: rows do not match the fold record")
        cut = plan[key[0]].test_start - pd.Timedelta(spec["embargo"])
        if _iso(cut) != r["embargo_cut"]:
            raise _bad(f"{key}: embargo cut")
        if r["status"] == REFUSED:
            if made or r["refusal"] not in (INSUFFICIENT_TRAINING, ONE_CLASS) or r["fitted"] is not None:
                raise _bad(f"{key}: a refused fold carries forecasts or a model")
        elif r["status"] == FITTED:
            tr = r["train"]
            if tr["admitted"] < spec["min_train_rows"] or not _utc(tr["latest_label_end"]) < cut \
                    or not _utc(tr["last_decision"]) < plan[key[0]].test_start:
                raise _bad(f"{key}: training rows are not strictly before the embargo cut")
            f = r["fitted"]
            if r["transform_sha256"] != _array_sha(f["mean"], f["scale"]) \
                    or r["model_sha256"] != _array_sha(f["coef"], [f["intercept"]]):
                raise _bad(f"{key}: fitted parameter hashes")
        else:
            raise _bad(f"{key}: status {r['status']!r}")
    if artifact["coverage"] != _coverage(artifact["folds"]):
        raise _bad("coverage summary")
    return {"artifact": ARTIFACT_VERSION, "sha256": artifact["sha256"], "spec_sha256": artifact["spec_sha256"],
            "values_sha256": artifact["values_sha256"], "rows": len(rows),
            "forecasts": sum(1 for r in rows if r[5] == FORECAST)}


def replay(artifact: Mapping[str, Any], bars: Mapping[str, FC.Bars], models: Sequence[ModelDef] = DEFAULT_MODELS,
           defs: Sequence[FC.FeatureDef] = FC.DEFAULT_FEATURES) -> Dict[str, Any]:
    """Re-run the artifact's recorded specification on ``bars`` and require the same forecasts. The bars may hold
    more recent history than the original run: the point-in-time inputs of every fold must match, the full
    fingerprints need not."""
    verify(artifact)
    spec = artifact["spec"]
    again = run(bars, spec["plan"], models, defs, spec["reference"], data_role=SYNTHETIC)
    if again["spec_sha256"] != artifact["spec_sha256"]:
        raise ForecastError("SPEC_MISMATCH", "the models, features or contract in use are not the recorded ones")
    old = {(r["fold"], r["model_id"]): r for r in artifact["folds"]}
    for r in again["folds"]:
        o = old[(r["fold"], r["model_id"])]
        if r["inputs_closed_before_test_end"] != o["inputs_closed_before_test_end"]:
            raise ForecastError("INPUT_MISMATCH", f"{r['fold']}: bars that closed before {r['test_end']} differ "
                                                  f"from the recorded run")
        if r["forecast_sha256"] != o["forecast_sha256"]:
            raise ForecastError("NOT_REPRODUCED", f"{r['fold']}/{r['model_id']}: forecasts differ")
    if again["values_sha256"] != artifact["values_sha256"]:
        raise ForecastError("NOT_REPRODUCED", "forecast rows differ")
    return {"reproduced": True, "values_sha256": again["values_sha256"],
            "full_inputs_identical": again["inputs"] == artifact["inputs"],
            "labels_identical": again["labels_sha256"] == artifact["labels_sha256"],
            "software_identical": again["software"] == artifact["software"]}


# ---------------------------------------------------------------------------------------------- views for I4
def _frame(table: Mapping[str, Any], time_columns: Sequence[str]) -> pd.DataFrame:
    df = pd.DataFrame(table["rows"], columns=table["columns"])
    for c in time_columns:
        df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
    return df.set_index(["model_id", "decision_time", "symbol"])


def forecast_frame(artifact: Mapping[str, Any]) -> pd.DataFrame:
    """The verified forecast rows, indexed by (model_id, decision_time, symbol)."""
    verify(artifact)
    df = _frame(artifact["forecasts"], ("decision_time", "feature_input_last_open", "feature_available_at",
                                        "forecast_available_at"))
    df["forecast"] = df["forecast"].astype(float)
    return df


def label_frame(artifact: Mapping[str, Any]) -> pd.DataFrame:
    """The verified evaluation labels of the same rows. A label may be used only once its ``label_end`` has passed."""
    verify(artifact)
    df = _frame(artifact["evaluation_labels"], ("decision_time", "label_end"))
    df["label_value"] = df["label_value"].astype(float)
    return df


def known_strictly_before(artifact: Mapping[str, Any], time) -> pd.DataFrame:
    """Forecasts published strictly before ``time``. A forecast decided at a bar's close is NOT known strictly
    before the next bar's open, which has the same timestamp."""
    df = forecast_frame(artifact)
    return df[(df["status"] == FORECAST) & (df["forecast_available_at"] < _utc(time))]


# ---------------------------------------------------------------------------------------------- files
def to_bytes(artifact: Mapping[str, Any]) -> bytes:
    verify(artifact)
    return _canonical(artifact) + b"\n"


def write(artifact: Mapping[str, Any], path: str) -> str:
    """Write a verified artifact once (an existing file is never replaced). Returns the SHA-256 of the file."""
    data = to_bytes(artifact)
    try:
        with open(path, "xb") as f:
            f.write(data)
    except FileExistsError:
        raise ForecastError("OUTPUT_EXISTS", path) from None
    return _sha(data)


def read(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        data = f.read()
    try:
        artifact = json.loads(data.decode("utf-8"))
    except ValueError as e:
        raise _bad(f"{path}: {e}") from None
    verify(artifact)
    if _canonical(artifact) + b"\n" != data:
        raise _bad(f"{path}: not in canonical form")
    return artifact
