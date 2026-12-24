"""I4: a first learned combiner of I3 out-of-fold forecasts (RESEARCH ONLY, offline, synthetic data only).

Takes one sealed I3 artifact (``of2.i3.fold_forecasts.v1``) as plain data, learns how to combine its constituent
forecasts on earlier folds, and compares the result on later held-out rows with fixed alternatives. It registers
nothing, reads no real data, simulates no account, places no orders and keeps no state. ``run`` refuses any data
role other than ``SYNTHETIC`` and any source that is not a synthetic I3 artifact.

**Source** (``check_source``): the I3 artifact is re-checked here from its documented format before anything is
used: version, evidence class, seal, specification hash, forecast and label hashes, per-fold forecast hashes,
unique keys, ordered disjoint folds, and every row inside its fold. Its fingerprints (seal, specification,
forecasts, labels, features, label spec, models, folds) are carried into the result. This module does not import
the I3 code; it reads the artifact as data.

**Folds** (``ensemble_plan``): declared explicitly, in time order: for each evaluation fold, the earlier I3 folds
its combiner may learn from. A training fold must end at or before the evaluation fold starts.

**Training rows** of an evaluation fold: rows of its declared training folds for which every constituent has a
forecast, the target is present, and the label ended strictly before ``test_start - embargo`` (the source's
five-day embargo). Every other candidate row is counted under a reason. Fewer than ``MIN_TRAIN_ROWS`` rows, or a
constituent or target without variation, refuses the fold with a stable reason.

**The combiner** (fixed before any evaluation; ``METHOD``)
- One declared output target: the target of ``target_model`` (default ``fwd_ret``, the forward log return). Loss:
  squared error.
- The constituents have different units (a predicted return, a raw probability). Each is standardised with the
  mean and standard deviation of the fold's training rows, and a ridge regression (fixed ``RIDGE_ALPHA``, with
  intercept) of the target on the standardised forecasts gives the weights. Sums are exact (``math.fsum``), rows
  are taken in (decision time, symbol) order, and a forecast is computed from its own row only.

**Compared on the same held-out rows** (rows where every constituent has a forecast)
- ``constituent:<id>``: the fixed constituent forecast in target units. A constituent that already forecasts the
  target is used as it is; any other is mapped by a one-variable straight-line fit on the fold's training rows
  (a unit transform, not a combination).
- ``static``: the preregistered fixed-weight combination (equal weights unless declared) of those target-unit
  forecasts.
- ``train_mean``: the mean of the training targets, the forecast of someone with no forecast.
- Paired squared-error differences, learned minus each alternative, on rows whose label has matured: mean,
  median, share of rows, and means of consecutive 21-date blocks. Twenty-day labels overlap, so rows are far from
  independent: these are descriptive figures on generated data. No claim is made and none is authorised.

**Times and execution.** ``combined_available_at`` is the latest constituent publication time, which the I3
simulation assigns as the decision time (the bar close). A daily bar's close has the same timestamp as the next
bar's open. This artifact simulates no account and grants no fill at that or any other time.

**Identities.** ``spec_sha256``: method, target, loss, transforms, weights, constants, plan and the source's
specification. ``values_sha256``: the combined rows only (no run label, no source seal). Per fold: training keys,
training matrix and fitted parameters. ``sha256`` seals the whole artifact. ``verify`` re-checks an artifact;
``replay`` recomputes it from a source artifact and requires the same combiner and the same rows.

**Evidence class:** synthetic, research only; never a forward observation.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ARTIFACT_VERSION = "of2.i4.learned_ensemble.v1"
SOURCE_VERSION = "of2.i3.fold_forecasts.v1"
METHOD = "ridge_on_fold_standardised_forecasts.v1"
SYNTHETIC = "SYNTHETIC"
EMBARGO = "5 days 00:00:00"
DAILY = "1 days 00:00:00"
MIN_TRAIN_ROWS = 50
RIDGE_ALPHA = 1.0
BLOCK_DATES = 21                                     # label horizon (20 bars) + 1: dates per descriptive block
DEFAULT_CONSTITUENTS = ("ridge_fwd_ret", "logit_y_up")
SOURCE_FORECAST_COLUMNS = ("model_id", "target", "fold", "symbol", "decision_time", "status", "forecast",
                           "feature_input_last_open", "feature_available_at", "forecast_available_at")
SOURCE_VALUE_COLUMNS = ("model_id", "target", "fold", "symbol", "decision_time", "status", "forecast",
                        "feature_available_at", "forecast_available_at")
SOURCE_LABEL_COLUMNS = ("model_id", "symbol", "decision_time", "label_status", "label_end", "label_value")
SOURCE_EVIDENCE_CLASS = "SYNTHETIC_RESEARCH_ONLY"
FORECAST, COMBINED, FITTED, REFUSED = "FORECAST", "COMBINED", "FITTED", "REFUSED"
CONSTITUENT_MISSING, FOLD_REFUSED, TARGET_MISSING = "CONSTITUENT_MISSING", "FOLD_REFUSED", "TARGET_MISSING"
ADMITTED, NOT_BEFORE_CUTOFF = "ADMITTED", "LABEL_END_NOT_BEFORE_CUTOFF"
INSUFFICIENT_TRAINING, DEGENERATE_CONSTITUENT, DEGENERATE_TARGET = (
    "INSUFFICIENT_TRAINING", "DEGENERATE_CONSTITUENT", "DEGENERATE_TARGET")
LABEL_COLUMNS = ("symbol", "decision_time", "label_status", "label_end", "label_value")
EVIDENCE = {"class": "SYNTHETIC_RESEARCH_ONLY", "data_role": SYNTHETIC, "eligible_forward_observation": False,
            "claims": "NONE AUTHORISED",
            "note": "A combiner fitted and compared on simulated out-of-fold forecasts of generated bars. Pipeline "
                    "mechanics only: not a forward observation and not evidence of performance."}
EXECUTION = {"grants_simulated_fill": False, "fill_rule": None, "account_simulated": False,
             "note": "A combined forecast decided at a daily bar's close has the same timestamp as the next bar's "
                     "open. This artifact simulates no account and assigns no fill at that or any other time; a "
                     "replay that trades needs its own explicit, tested availability and fill rule."}


class EnsembleError(ValueError):
    """A source, plan, configuration or artifact this module refuses. ``code`` is stable and machine-readable."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _utc(ts) -> pd.Timestamp:
    try:
        t = pd.Timestamp(ts)
    except (ValueError, TypeError) as e:
        raise EnsembleError("BAD_TIME", f"{ts!r}: {e}") from None
    if pd.isna(t):
        raise EnsembleError("BAD_TIME", repr(ts))
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _iso(t) -> str:
    return pd.Timestamp(t).tz_convert("UTC").isoformat()


def software() -> Dict[str, str]:
    with open(__file__, "rb") as f:
        code = f.read().replace(b"\r\n", b"\n")
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "learned_ensemble_sha256": _sha(code)}


def _counts(values) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------------------------- the I3 source
def _source_values_sha(rows: Sequence[Sequence]) -> str:
    pick = [SOURCE_FORECAST_COLUMNS.index(c) for c in SOURCE_VALUE_COLUMNS]
    ordered = sorted(([r[i] for i in pick] for r in rows), key=lambda r: (r[0], r[4], r[3]))
    return _sha(_canonical({"artifact": SOURCE_VERSION, "columns": list(SOURCE_VALUE_COLUMNS), "rows": ordered}))


def _bad_source(detail: str) -> EnsembleError:
    return EnsembleError("SOURCE_INVALID", detail)


def check_source(source: Mapping[str, Any]) -> Dict[str, Any]:
    """Re-check an I3 artifact from its documented format and return the fingerprints carried forward. Raises
    ``SOURCE_INVALID``, ``SOURCE_INCOMPATIBLE``, ``SOURCE_NOT_SYNTHETIC`` or ``DUPLICATE_KEY``."""
    try:
        return _check_source(source)
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise _bad_source(f"malformed: {type(e).__name__}: {e}") from None


def _check_source(source: Mapping[str, Any]) -> Dict[str, Any]:
    if not isinstance(source, Mapping) or source.get("artifact") != SOURCE_VERSION:
        raise EnsembleError("SOURCE_INCOMPATIBLE", f"not a {SOURCE_VERSION} artifact: "
                                                   f"{source.get('artifact') if isinstance(source, Mapping) else type(source).__name__!r}")
    ev = source["evidence"]
    if ev.get("class") != SOURCE_EVIDENCE_CLASS or ev.get("data_role") != SYNTHETIC \
            or ev.get("eligible_forward_observation") is not False:
        raise EnsembleError("SOURCE_NOT_SYNTHETIC", f"evidence {ev.get('class')!r}, role {ev.get('data_role')!r}")
    if source["execution"].get("grants_simulated_fill") is not False:
        raise _bad_source("the source claims to grant a simulated fill")
    body = {k: v for k, v in source.items() if k != "sha256"}
    try:
        seal = _sha(_canonical(body))
    except (TypeError, ValueError) as e:
        raise _bad_source(f"not canonical: {e}") from None
    if source.get("sha256") != seal:
        raise _bad_source("the seal does not match the content")
    spec = source["spec"]
    if source["spec_sha256"] != _sha(_canonical(spec)) or spec.get("artifact") != SOURCE_VERSION:
        raise _bad_source("specification hash")
    if spec.get("interval") != DAILY or spec.get("embargo") != EMBARGO:
        raise EnsembleError("SOURCE_INCOMPATIBLE", f"interval {spec.get('interval')!r}, embargo "
                                                   f"{spec.get('embargo')!r}: daily bars and the {EMBARGO} embargo only")
    fc, lb = source["forecasts"], source["evaluation_labels"]
    if fc["columns"] != list(SOURCE_FORECAST_COLUMNS) or lb["columns"] != list(SOURCE_LABEL_COLUMNS):
        raise EnsembleError("SOURCE_INCOMPATIBLE", "forecast or label columns are not those of the I3 format")
    rows, labels = fc["rows"], lb["rows"]
    if source["values_sha256"] != _source_values_sha(rows) or source["labels_sha256"] != _sha(_canonical(labels)):
        raise _bad_source("forecast or label hash")
    if any(len(r) != len(SOURCE_FORECAST_COLUMNS) for r in rows) or any(len(r) != len(SOURCE_LABEL_COLUMNS)
                                                                        for r in labels):
        raise _bad_source("a row has the wrong number of fields")
    keys = [(r[0], r[4], r[3]) for r in rows]
    if len(set(keys)) != len(keys):
        raise EnsembleError("DUPLICATE_KEY", "a (model, decision time, symbol) appears more than once in the source")
    if keys != [(r[0], r[2], r[1]) for r in labels]:
        raise _bad_source("forecast and label keys differ")
    plan = [(f["name"], _utc(f["test_start"]), _utc(f["test_end"])) for f in spec["plan"]]
    names = [f[0] for f in plan]
    if not plan or len(set(names)) != len(names) or any(s >= e for _, s, e in plan) \
            or any(a[2] > b[1] for a, b in zip(plan, plan[1:])):
        raise _bad_source("the fold plan is not ordered, disjoint and half-open")
    window = {n: (s, e) for n, s, e in plan}
    models = {m["model_id"]: m for m in spec["models"]}
    if len(models) != len(spec["models"]):
        raise _bad_source("duplicate model ids")
    by_fold: Dict[Tuple[str, str], List] = {}
    for r in rows:
        model_id, target, fold, _, decision, status, value, _, _, fc_at = r
        if model_id not in models or models[model_id]["target"] != target or fold not in window:
            raise _bad_source(f"row of unknown model or fold: {r[:5]}")
        t = _utc(decision)
        if not window[fold][0] <= t < window[fold][1]:
            raise _bad_source(f"{decision} is outside fold {fold}")
        if status == FORECAST:
            if not (isinstance(value, float) and math.isfinite(value)) or fc_at != decision:
                raise _bad_source(f"forecast row {r[:5]}")
        elif value is not None or fc_at is not None:
            raise _bad_source(f"a row without a forecast carries one: {r[:5]}")
        by_fold.setdefault((fold, model_id), []).append(r)
    records = {(r["fold"], r["model_id"]): r for r in source["folds"]}
    if set(records) != {(f, m) for f in names for m in models} or len(records) != len(source["folds"]):
        raise _bad_source("fold records do not cover every fold and model exactly once")
    for key, r in records.items():
        mine = by_fold.get(key, [])
        if r["forecast_sha256"] != _source_values_sha(mine):
            raise _bad_source(f"{key}: rows do not match the fold record")
        if r["status"] not in (FITTED, REFUSED) or (r["status"] == REFUSED and any(x[5] == FORECAST for x in mine)):
            raise _bad_source(f"{key}: a refused fold carries forecasts, or its status is unknown")
    return {"artifact": SOURCE_VERSION, "sha256": source["sha256"], "spec_sha256": source["spec_sha256"],
            "values_sha256": source["values_sha256"], "labels_sha256": source["labels_sha256"],
            "feature_set_sha256": spec.get("feature_set_sha256"), "label_spec_sha256": spec.get("label_spec_sha256"),
            "contract": spec.get("contract"), "embargo": spec["embargo"], "interval": spec["interval"],
            "forecast_availability_rule": spec.get("forecast_availability_rule"),
            "models": {m: _sha(_canonical(d)) for m, d in sorted(models.items())},
            "model_targets": {m: d["target"] for m, d in sorted(models.items())},
            "plan": [{"name": n, "test_start": _iso(s), "test_end": _iso(e)} for n, s, e in plan],
            "folds": {f"{f}/{m}": {"status": r["status"], "refusal": r["refusal"],
                                   "forecast_sha256": r["forecast_sha256"]}
                      for (f, m), r in sorted(records.items())},
            "feature_inputs": dict(source["inputs"]["feature_inputs"]),
            "label_inputs": dict(source["inputs"]["label_inputs"])}


# ---------------------------------------------------------------------------------------------- the declared folds
def ensemble_plan(plan: Sequence, source_plan: Sequence[Mapping[str, str]]) -> List[Dict[str, Any]]:
    """Declared evaluation folds in time order, each with the earlier source folds it learns from:
    ``[{"evaluate": name, "train": [names]}, ...]`` (or ``(evaluate, [train])`` pairs)."""
    window = {f["name"]: (_utc(f["test_start"]), _utc(f["test_end"])) for f in source_plan}
    out: List[Dict[str, Any]] = []
    for item in plan:
        if isinstance(item, Mapping):
            item = (item.get("evaluate"), item.get("train"))
        try:
            ev, train = item
        except (TypeError, ValueError):
            raise EnsembleError("BAD_PLAN", f"{item!r} is not (evaluate, [train folds])") from None
        if not isinstance(ev, str) or isinstance(train, str) or not isinstance(train, (list, tuple)) \
                or not all(isinstance(t, str) for t in train):
            raise EnsembleError("BAD_PLAN", f"{item!r}: fold names must be strings")
        for name in [ev] + list(train):
            if name not in window:
                raise EnsembleError("UNKNOWN_FOLD", f"{name!r} is not a fold of the source ({sorted(window)})")
        if not train:
            raise EnsembleError("NO_TRAIN_FOLDS", f"{ev}: declare the earlier folds its combiner learns from")
        if len(set(train)) != len(train):
            raise EnsembleError("DUPLICATE_TRAIN_FOLD", f"{ev}: {sorted(t for t in train if list(train).count(t) > 1)}")
        if ev in {x["evaluate"] for x in out}:
            raise EnsembleError("DUPLICATE_EVAL_FOLD", ev)
        if out and window[ev][0] < window[out[-1]["evaluate"]][0]:
            raise EnsembleError("EVAL_ORDER", f"{ev} starts before {out[-1]['evaluate']}")
        late = [t for t in train if window[t][1] > window[ev][0]]
        if late:
            raise EnsembleError("TRAIN_FOLD_NOT_EARLIER", f"{ev}: {late} do not end at or before its start "
                                                          f"({_iso(window[ev][0])})")
        out.append({"evaluate": ev, "train": sorted(train, key=lambda n: window[n][0])})
    if not out:
        raise EnsembleError("NO_FOLDS", "empty ensemble plan")
    return out


# ---------------------------------------------------------------------------------------------- exact arithmetic
def _mean(v: Sequence[float]) -> float:
    return math.fsum(v) / len(v)


def _fit(cols: List[List[float]], y: List[float], identity: Sequence[bool]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Fold-fitted standardisation, ridge weights and unit transforms from the training rows (or a refusal)."""
    n = len(y)
    ybar = _mean(y)
    yc = [v - ybar for v in y]
    if math.fsum(v * v for v in yc) <= 0.0:
        return None, DEGENERATE_TARGET
    means, sds, zs, units = [], [], [], []
    for k, col in enumerate(cols):
        m = _mean(col)
        c = [v - m for v in col]
        ss = math.fsum(v * v for v in c)
        sd = math.sqrt(ss / n)
        if not math.isfinite(sd) or sd <= 1e-12 * max(1.0, abs(m)):
            return None, DEGENERATE_CONSTITUENT
        means.append(m)
        sds.append(sd)
        zs.append([v / sd for v in c])
        if identity[k]:
            units.append({"kind": "identity", "intercept": 0.0, "slope": 1.0})
        else:
            b = math.fsum(a * t for a, t in zip(c, yc)) / ss
            units.append({"kind": "fold_fitted_line", "intercept": ybar - b * m, "slope": b})
    k = len(cols)
    gram = np.array([[math.fsum(a * b for a, b in zip(zs[i], zs[j])) for j in range(k)] for i in range(k)])
    rhs = np.array([math.fsum(a * t for a, t in zip(zs[i], yc)) for i in range(k)])
    weights = np.linalg.solve(gram + RIDGE_ALPHA * np.eye(k), rhs)
    if not np.isfinite(weights).all():
        return None, DEGENERATE_CONSTITUENT
    return {"target_mean": ybar, "means": means, "sds": sds, "weights": [float(w) for w in weights],
            "ridge_alpha": RIDGE_ALPHA, "unit_transforms": units}, None


def predict_row(fitted: Mapping[str, Any], forecasts: Sequence[float], static_weights: Sequence[float]) -> Dict[str, Any]:
    """Every arm's forecast for one row, from that row's constituent forecasts and the fold's fitted numbers."""
    z = [(f - m) / s for f, m, s in zip(forecasts, fitted["means"], fitted["sds"])]
    units = [u["intercept"] + u["slope"] * f for u, f in zip(fitted["unit_transforms"], forecasts)]
    return {"learned": math.fsum([fitted["target_mean"]] + [w * v for w, v in zip(fitted["weights"], z)]),
            "constituents": units, "static": math.fsum(w * u for w, u in zip(static_weights, units)),
            "train_mean": fitted["target_mean"]}


# ---------------------------------------------------------------------------------------------- comparison
def _paired(arm_names: Sequence[str], rows: Sequence[Tuple[str, List[float], float]]) -> Dict[str, Any]:
    """Squared-error comparison on matched rows. ``rows``: (decision date, [forecast per arm], target)."""
    if not rows:
        return {"rows": 0, "mean_squared_error": {}, "learned_minus": {}, "dates": 0, "blocks": 0}
    loss = [[(p - y) ** 2 for p in preds] for _, preds, y in rows]
    mse = {a: _mean([row[i] for row in loss]) for i, a in enumerate(arm_names)}
    li = arm_names.index("learned")
    out: Dict[str, Any] = {"rows": len(rows), "mean_squared_error": mse, "learned_minus": {},
                           "dates": len({d for d, _, _ in rows}), "block_dates": BLOCK_DATES}
    dates = sorted({d for d, _, _ in rows})
    block_of = {d: i // BLOCK_DATES for i, d in enumerate(dates)}
    out["blocks"] = len(set(block_of.values()))
    for i, a in enumerate(arm_names):
        if i == li:
            continue
        d = [row[li] - row[i] for row in loss]
        by_block: Dict[int, List[float]] = {}
        for (date, _, _), v in zip(rows, d):
            by_block.setdefault(block_of[date], []).append(v)
        means = [_mean(by_block[b]) for b in sorted(by_block)]
        out["learned_minus"][a] = {
            "mean_difference": _mean(d), "median_difference": float(np.median(d)),
            "share_of_rows_learned_lower": sum(1 for v in d if v < 0) / len(d),
            "share_of_rows_equal": sum(1 for v in d if v == 0) / len(d),
            "block_mean_differences": means, "blocks_learned_lower": sum(1 for v in means if v < 0),
            "blocks_learned_higher": sum(1 for v in means if v > 0)}
    return out


# ---------------------------------------------------------------------------------------------- the run
def _values_sha(columns: Sequence[str], rows: Sequence[Sequence]) -> str:
    ordered = sorted((list(r) for r in rows), key=lambda r: (r[2], r[1]))
    return _sha(_canonical({"artifact": ARTIFACT_VERSION, "columns": list(columns), "rows": ordered}))


def run(source: Mapping[str, Any], plan: Sequence, constituents: Sequence[str] = DEFAULT_CONSTITUENTS,
        target_model: str = "ridge_fwd_ret", static_weights: Optional[Mapping[str, float]] = None,
        data_role: Optional[str] = None, created_utc: Optional[str] = None) -> Dict[str, Any]:
    """Fit the combiner fold by fold and compare it on held-out rows. Returns a sealed, JSON-serialisable artifact.
    ``data_role`` must be stated and must be ``SYNTHETIC``. ``created_utc`` labels the run and is no part of any
    identity but the seal."""
    if data_role != SYNTHETIC:
        raise EnsembleError("DATA_ROLE_NOT_AUTHORISED", f"{data_role!r}: this batch runs on synthetic forecasts only; "
                                                        f"state data_role={SYNTHETIC!r}")
    src = check_source(source)
    constituents = list(constituents)
    if len(constituents) < 2 or len(set(constituents)) != len(constituents):
        raise EnsembleError("BAD_CONSTITUENTS", f"{constituents}: at least two different forecasts are combined")
    missing = [m for m in constituents if m not in src["model_targets"]]
    if missing:
        raise EnsembleError("UNKNOWN_CONSTITUENT", f"{missing} not in the source ({sorted(src['model_targets'])})")
    if target_model not in constituents:
        raise EnsembleError("BAD_TARGET", f"{target_model!r} must be one of the constituents: its target is the "
                                          f"declared output target")
    target = src["model_targets"][target_model]
    identity = [src["model_targets"][m] == target for m in constituents]
    if static_weights is None:
        static = [1.0 / len(constituents)] * len(constituents)
    else:
        if set(static_weights) != set(constituents):
            raise EnsembleError("BAD_STATIC_WEIGHTS", "one fixed weight per constituent")
        static = [float(static_weights[m]) for m in constituents]
        if any(not math.isfinite(w) or w < 0 for w in static) or abs(math.fsum(static) - 1.0) > 1e-12:
            raise EnsembleError("BAD_STATIC_WEIGHTS", "fixed weights must be non-negative and sum to 1")
    folds = ensemble_plan(plan, src["plan"])
    window = {f["name"]: (_utc(f["test_start"]), _utc(f["test_end"])) for f in src["plan"]}
    embargo = pd.Timedelta(src["embargo"])

    by_model: Dict[str, Dict[Tuple[str, str], Tuple[str, str, Optional[float], Optional[str]]]] = {m: {} for m in constituents}
    for r in source["forecasts"]["rows"]:
        if r[0] in by_model:
            by_model[r[0]][(r[4], r[3])] = (r[2], r[5], r[6], r[9])
    label = {(r[2], r[1]): (r[3], r[4], r[5]) for r in source["evaluation_labels"]["rows"] if r[0] == target_model}
    keys = sorted(by_model[target_model])
    for m in constituents:
        if sorted(by_model[m]) != keys:
            raise EnsembleError("SOURCE_INCOMPATIBLE", f"{m} and {target_model} do not cover the same rows")
    fold_of = {k: by_model[target_model][k][0] for k in keys}
    when = {k: _utc(k[0]) for k in keys}

    def missing_reason(key) -> Optional[str]:
        for m in constituents:
            status = by_model[m][key][1]
            if status != FORECAST:
                return f"{CONSTITUENT_MISSING}:{m}:{status}"
        return None

    arm_names = ["learned"] + [f"constituent:{m}" for m in constituents] + ["static", "train_mean"]
    columns = ["fold", "symbol", "decision_time", "status"] + arm_names + ["combined_available_at"]
    rows_out, labels_out, records, pooled = [], [], [], []
    for item in folds:
        ev = item["evaluate"]
        start = window[ev][0]
        cutoff = start - embargo
        # ---- training rows: earlier folds, every constituent present, label known strictly before the cutoff
        cand = [k for k in keys if fold_of[k] in item["train"]]
        reasons, train_keys = [], []
        for k in cand:
            reason = missing_reason(k)
            if reason is None:
                lstat, lend, lval = label[k]
                if lval is None:
                    reason = f"{TARGET_MISSING}:{lstat}"
                elif lend is None or not _utc(lend) < cutoff:
                    reason = NOT_BEFORE_CUTOFF
                else:
                    reason = ADMITTED
                    train_keys.append(k)
            reasons.append(reason)
        if any(not when[k] < start for k in train_keys):
            raise EnsembleError("LEAKAGE", f"{ev}: a training row is not decided before the fold")
        cols = [[by_model[m][k][2] for k in train_keys] for m in constituents]
        y = [label[k][2] for k in train_keys]
        ends = [_utc(label[k][1]) for k in train_keys]
        train = {"folds": item["train"], "candidates": len(cand), "admitted": len(train_keys),
                 "omitted": _counts(r for r in reasons if r != ADMITTED),
                 "first_decision": train_keys[0][0] if train_keys else None,
                 "last_decision": max(k[0] for k in train_keys) if train_keys else None,
                 "latest_label_end": _iso(max(ends)) if ends else None,
                 "keys_sha256": _sha(_canonical([list(k) for k in train_keys])),
                 "matrix_sha256": _sha(_canonical([cols, y]))}
        fitted, refusal = (None, INSUFFICIENT_TRAINING) if len(train_keys) < MIN_TRAIN_ROWS else _fit(cols, y, identity)
        # ---- held-out rows of the evaluation fold: combined wherever every constituent has a forecast
        fold_rows, matched = [], []
        for k in [x for x in keys if fold_of[x] == ev]:
            lstat, lend, lval = label[k]
            labels_out.append([k[1], k[0], lstat, lend, lval])
            reason = missing_reason(k)
            if fitted is None:
                status, values, at = f"{FOLD_REFUSED}:{refusal}", [None] * len(arm_names), None
            elif reason is not None:
                status, values, at = reason, [None] * len(arm_names), None
            else:
                p = predict_row(fitted, [by_model[m][k][2] for m in constituents], static)
                values = [p["learned"]] + p["constituents"] + [p["static"], p["train_mean"]]
                if not all(math.isfinite(v) for v in values):
                    raise EnsembleError("NON_FINITE_FORECAST", f"{ev}: {k}")
                status, at = COMBINED, max(by_model[m][k][3] for m in constituents)
                if lval is not None:
                    matched.append((k[0], values, lval))
            fold_rows.append([ev, k[1], k[0], status] + values + [at])
        rows_out += fold_rows
        made = [r for r in fold_rows if r[3] == COMBINED]
        comparison = _paired(arm_names, matched)
        pooled += matched
        records.append({
            "evaluate": ev, "test_start": _iso(start), "test_end": _iso(window[ev][1]), "training_cutoff": _iso(cutoff),
            "status": FITTED if fitted is not None else REFUSED, "refusal": refusal, "train": train, "fitted": fitted,
            "fitted_sha256": None if fitted is None else _sha(_canonical(fitted)),
            "test": {"rows": len(fold_rows), "combined": len(made),
                     "omitted": _counts(r[3] for r in fold_rows if r[3] != COMBINED)},
            "label_coverage": {"combined_with_label": len(matched),
                               "combined_without_label": _counts(label[(r[2], r[1])][0] for r in made
                                                                 if label[(r[2], r[1])][2] is None)},
            "values_sha256": _values_sha(columns, fold_rows), "comparison": comparison})
    rows_out.sort(key=lambda r: (r[2], r[1]))
    labels_out.sort(key=lambda r: (r[1], r[0]))
    row_keys = [(r[2], r[1]) for r in rows_out]
    if len(set(row_keys)) != len(row_keys):
        raise EnsembleError("DUPLICATE_KEY", "a (decision time, symbol) was combined more than once")
    spec = {"artifact": ARTIFACT_VERSION, "method": METHOD, "target_model": target_model, "target": target,
            "loss": "squared_error", "output": "predicted_" + target, "constituents": constituents,
            "standardisation": "fold training mean and standard deviation of each constituent forecast",
            "unit_transforms": {m: "identity" if same else "fold_fitted_line" for m, same in zip(constituents, identity)},
            "static_weights": dict(zip(constituents, static)), "arms": arm_names, "ridge_alpha": RIDGE_ALPHA,
            "min_train_rows": MIN_TRAIN_ROWS, "embargo": src["embargo"], "block_dates": BLOCK_DATES, "plan": folds,
            "source_artifact": SOURCE_VERSION, "source_spec_sha256": src["spec_sha256"]}
    comparison = {"folds": {r["evaluate"]: r["comparison"] for r in records}, "pooled": _paired(arm_names, pooled),
                  "note": "Descriptive only. Twenty-day labels overlap, so rows are not independent; no test is "
                          "applied and no claim is made."}
    body = {
        "artifact": ARTIFACT_VERSION, "evidence": dict(EVIDENCE), "execution": dict(EXECUTION),
        "times": {"combined_available_at": "the latest constituent forecast_available_at, which the source assigns "
                                           "as the decision time (bar close); nothing is measured",
                  "source_rule": src["forecast_availability_rule"]},
        "spec": spec, "spec_sha256": _sha(_canonical(spec)), "source": src,
        "software": software(),
        "folds": records, "forecasts": {"columns": columns, "rows": rows_out},
        "values_sha256": _values_sha(columns, rows_out),
        "evaluation_labels": {"columns": list(LABEL_COLUMNS), "rows": labels_out},
        "labels_sha256": _sha(_canonical(labels_out)),
        "comparison": comparison, "comparison_sha256": _sha(_canonical(comparison)),
        "coverage": _coverage(records), "run": {"created_utc": created_utc}}
    return {**body, "sha256": _sha(_canonical(body))}


def _coverage(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    c: Dict[str, Any] = {"folds": len(records), "folds_refused": {}, "test_rows": 0, "combined": 0, "omitted": {},
                         "combined_with_label": 0, "combined_without_label": {}}
    for r in records:
        if r["status"] == REFUSED:
            c["folds_refused"][r["refusal"]] = c["folds_refused"].get(r["refusal"], 0) + 1
        c["test_rows"] += r["test"]["rows"]
        c["combined"] += r["test"]["combined"]
        c["combined_with_label"] += r["label_coverage"]["combined_with_label"]
        for key, part in (("omitted", r["test"]["omitted"]),
                          ("combined_without_label", r["label_coverage"]["combined_without_label"])):
            for reason, n in part.items():
                c[key][reason] = c[key].get(reason, 0) + n
    return c


# ---------------------------------------------------------------------------------------------- verification
def _bad(detail: str) -> EnsembleError:
    return EnsembleError("ARTIFACT_INVALID", detail)


def verify(artifact: Mapping[str, Any]) -> Dict[str, Any]:
    """Re-check everything an I4 artifact records about itself. Raises ``ARTIFACT_INVALID`` or ``DUPLICATE_KEY``."""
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
    if artifact["spec_sha256"] != _sha(_canonical(spec)) or spec.get("method") != METHOD \
            or spec["source_spec_sha256"] != artifact["source"]["spec_sha256"]:
        raise _bad("specification")
    columns, rows = artifact["forecasts"]["columns"], artifact["forecasts"]["rows"]
    arms = spec["arms"]
    if columns != ["fold", "symbol", "decision_time", "status"] + arms + ["combined_available_at"] \
            or artifact["evaluation_labels"]["columns"] != list(LABEL_COLUMNS):
        raise _bad("columns")
    labels = artifact["evaluation_labels"]["rows"]
    if artifact["values_sha256"] != _values_sha(columns, rows) or artifact["labels_sha256"] != _sha(_canonical(labels)) \
            or artifact["comparison_sha256"] != _sha(_canonical(artifact["comparison"])):
        raise _bad("forecast, label or comparison hash")
    if any(len(r) != len(columns) for r in rows):
        raise _bad("a row has the wrong number of fields")
    keys = [(r[2], r[1]) for r in rows]
    if len(set(keys)) != len(keys):
        raise EnsembleError("DUPLICATE_KEY", "a (decision time, symbol) appears more than once")
    if keys != [(r[1], r[0]) for r in labels]:
        raise _bad("forecast and label keys differ")
    window = {f["name"]: (_utc(f["test_start"]), _utc(f["test_end"])) for f in artifact["source"]["plan"]}
    plan = ensemble_plan(spec["plan"], artifact["source"]["plan"])
    if plan != spec["plan"]:
        raise _bad("the plan is not in its declared form")
    records = {r["evaluate"]: r for r in artifact["folds"]}
    if list(records) != [p["evaluate"] for p in plan] or len(records) != len(artifact["folds"]):
        raise _bad("fold records do not follow the plan")
    by_fold: Dict[str, List] = {}
    for r in rows:
        fold, _, decision, status = r[:4]
        values, at = r[4:-1], r[-1]
        if fold not in records or not window[fold][0] <= _utc(decision) < window[fold][1]:
            raise _bad(f"{decision} is outside fold {fold}")
        if status == COMBINED:
            if not all(isinstance(v, float) and math.isfinite(v) for v in values) or at != decision:
                raise _bad(f"combined row {r[:4]}")
        elif any(v is not None for v in values) or at is not None:
            raise _bad(f"a row without a combined forecast carries one: {r[:4]}")
        by_fold.setdefault(fold, []).append(r)
    embargo = pd.Timedelta(spec["embargo"])
    for name, r in records.items():
        mine = by_fold.get(name, [])
        made = [x for x in mine if x[3] == COMBINED]
        if r["values_sha256"] != _values_sha(columns, mine) or r["test"]["rows"] != len(mine) \
                or r["test"]["combined"] != len(made):
            raise _bad(f"{name}: rows do not match the fold record")
        cutoff = window[name][0] - embargo
        if r["training_cutoff"] != _iso(cutoff) or r["train"]["folds"] != next(
                p["train"] for p in plan if p["evaluate"] == name):
            raise _bad(f"{name}: training cutoff or folds")
        if r["status"] == REFUSED:
            if made or r["fitted"] is not None or r["refusal"] not in (INSUFFICIENT_TRAINING, DEGENERATE_CONSTITUENT,
                                                                      DEGENERATE_TARGET):
                raise _bad(f"{name}: a refused fold carries forecasts or a fit")
        elif r["status"] == FITTED:
            tr = r["train"]
            if tr["admitted"] < spec["min_train_rows"] or not _utc(tr["latest_label_end"]) < cutoff \
                    or not _utc(tr["last_decision"]) < window[name][0] \
                    or r["fitted_sha256"] != _sha(_canonical(r["fitted"])):
                raise _bad(f"{name}: training is not strictly before the cutoff, or the fit does not match its hash")
        else:
            raise _bad(f"{name}: status {r['status']!r}")
    if artifact["coverage"] != _coverage(artifact["folds"]):
        raise _bad("coverage summary")
    return {"artifact": ARTIFACT_VERSION, "sha256": artifact["sha256"], "spec_sha256": artifact["spec_sha256"],
            "values_sha256": artifact["values_sha256"], "source_sha256": artifact["source"]["sha256"],
            "rows": len(rows), "combined": sum(1 for r in rows if r[3] == COMBINED)}


def replay(artifact: Mapping[str, Any], source: Mapping[str, Any]) -> Dict[str, Any]:
    """Recompute an I4 artifact from an I3 artifact with the recorded configuration and require the same combiner
    and the same combined rows. The source may hold later history than the original (labels that have matured,
    rows added after the last fold): the specification and every fold's training rows and fit must still match."""
    verify(artifact)
    spec = artifact["spec"]
    again = run(source, spec["plan"], spec["constituents"], spec["target_model"], spec["static_weights"],
                data_role=SYNTHETIC)
    if again["spec_sha256"] != artifact["spec_sha256"]:
        raise EnsembleError("SPEC_MISMATCH", "the source's specification or the combiner configuration differs")
    old = {r["evaluate"]: r for r in artifact["folds"]}
    for r in again["folds"]:
        o = old[r["evaluate"]]
        for key in ("keys_sha256", "matrix_sha256"):
            if r["train"][key] != o["train"][key]:
                raise EnsembleError("NOT_REPRODUCED", f"{r['evaluate']}: training rows differ ({key})")
        if r["fitted"] != o["fitted"] or r["values_sha256"] != o["values_sha256"]:
            raise EnsembleError("NOT_REPRODUCED", f"{r['evaluate']}: the fit or the combined rows differ")
    if again["values_sha256"] != artifact["values_sha256"]:
        raise EnsembleError("NOT_REPRODUCED", "combined rows differ")
    return {"reproduced": True, "values_sha256": again["values_sha256"],
            "source_identical": again["source"]["sha256"] == artifact["source"]["sha256"],
            "labels_identical": again["labels_sha256"] == artifact["labels_sha256"],
            "comparison_identical": again["comparison_sha256"] == artifact["comparison_sha256"]}


# ---------------------------------------------------------------------------------------------- views
def forecast_frame(artifact: Mapping[str, Any]) -> pd.DataFrame:
    """The verified combined rows, indexed by (decision_time, symbol)."""
    verify(artifact)
    df = pd.DataFrame(artifact["forecasts"]["rows"], columns=artifact["forecasts"]["columns"])
    for c in ("decision_time", "combined_available_at"):
        df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
    for c in artifact["spec"]["arms"]:
        df[c] = df[c].astype(float)
    return df.set_index(["decision_time", "symbol"])


def known_strictly_before(artifact: Mapping[str, Any], time) -> pd.DataFrame:
    """Combined forecasts published strictly before ``time``. One decided at a bar's close is NOT known strictly
    before the next bar's open, which has the same timestamp."""
    df = forecast_frame(artifact)
    return df[(df["status"] == COMBINED) & (df["combined_available_at"] < _utc(time))]


def to_bytes(artifact: Mapping[str, Any]) -> bytes:
    verify(artifact)
    return _canonical(artifact) + b"\n"
