"""Strategy approval controls for the app's paper trader.

Two paper modes, kept apart:

- ``approved`` (default): a new entry needs evidence. A strategy may enter only when ``core.selection``
  approves it for the current market regime, which requires a v2 validation run that passed both VAL
  eligibility and the single final TEST. Today nothing is approved, so this mode takes no new entries.
  Open positions are always managed (stops, take-profits, signal exits).
- ``experimental``: entries are taken from strategies that are not approved. Everything is recorded in a
  separate ledger (``state/paper_experimental``), every record is labelled, and the results are not
  evidence of an edge.

Approval comes only from ``core.selection.load_approvals``. The v1 final-test report is read for display
text only; it can never approve anything.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

APPROVED = "approved"
EXPERIMENTAL = "experimental"
MODES = (APPROVED, EXPERIMENTAL)

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
V1_TEST_REPORT = os.path.join(APP_ROOT, "docs", "validation", "stage2_test.md")
V1_COST_SCENARIO = "CoinEx-level costs"   # the decision scenario; the 0.1% fee rows are "info only"


class MLNotApproved(ValueError):
    """An ML filter that is not independently verified was offered to the approved paper account."""


def _bundle_problem(bundle: Any) -> Optional[str]:
    from core.ml_filter import FEATURES, MODEL_VERSION
    if not isinstance(bundle, dict):
        return f"bundle is a {type(bundle).__name__}, not a dict"
    report = bundle.get("report")
    if not isinstance(report, dict):
        return "bundle has no 'report' dict"
    if report.get("version") != MODEL_VERSION:            # the same check as core.ml_filter.load_bundle
        return f"report version {report.get('version')!r} is not the supported version {MODEL_VERSION}"
    features = bundle.get("features")
    if not isinstance(features, list) or not features:   # a tuple is read by pandas as ONE column label
        return "bundle has no 'features' list"
    if not all(isinstance(f, str) for f in features) or len(set(features)) != len(features):
        return "'features' must be distinct column names"
    unknown = [f for f in features if f not in FEATURES]
    if unknown:
        return f"'features' names columns core.ml_filter does not build: {unknown}"
    model = bundle.get("model")
    if model is None:
        return "bundle has no model"
    if not callable(getattr(model, "predict_proba", None)):
        return f"model ({type(model).__name__}) has no callable predict_proba()"
    n_in = getattr(model, "n_features_in_", None)          # fitted scikit-learn models record what they expect
    if n_in is not None and int(n_in) != len(features):
        return f"model expects {n_in} features but the bundle lists {len(features)}"
    names = getattr(model, "feature_names_in_", None)
    if names is not None and [str(n) for n in names] != list(features):
        return "model was fitted on different feature columns than the bundle lists"
    classes = getattr(model, "classes_", None)           # column 1 is read as P(take-profit first), label 1
    if classes is not None and list(classes) != [0, 1]:
        return f"model classes are {list(classes)}; core.ml_filter reads column 1 as label 1 of labels [0, 1]"
    # Probe through the same expression core.ml_filter.predict_proba uses, on several rows (zeros, ones, minus
    # ones, three fixed random rows) of the full FEATURES frame that build_features returns.
    rows = np.vstack([np.zeros(len(FEATURES)), np.ones(len(FEATURES)), -np.ones(len(FEATURES)),
                      np.random.default_rng(0).normal(size=(3, len(FEATURES)))])
    X = pd.DataFrame(rows, columns=FEATURES)
    ok = X.notna().all(axis=1)
    out = pd.Series(np.nan, index=X.index)
    try:
        out[ok] = model.predict_proba(X[ok][features])[:, 1]
        values = out.to_numpy(dtype=float)
    except Exception as exc:
        return f"model.predict_proba() failed on test rows ({type(exc).__name__}: {exc})"
    if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
        return "model.predict_proba() returned values that are not probabilities"
    return None


def ml_bundle_problem(bundle: Any) -> Optional[str]:
    """Why ``bundle`` cannot be used as an ML filter, or None if it can.

    The requirements are those of ``core.ml_filter``. ``load_bundle`` accepts only a dict whose
    ``report["version"]`` equals ``MODEL_VERSION``. ``predict_proba`` calls
    ``bundle["model"].predict_proba(X[bundle["features"]])[:, 1]``, where ``X`` holds the ``FEATURES`` columns. So:
    - the report is a dict with the supported version;
    - ``features`` is a non-empty *list* (pandas reads a tuple as a single column label) of distinct ``FEATURES``
      names;
    - the model is not None, has a callable ``predict_proba``, agrees with that list when it records its fitted
      columns, and has classes ``[0, 1]`` when it records them;
    - one probe through the same indexing and ``[:, 1]`` assignment as ``predict_proba``, on six fixed rows,
      gives finite values in [0, 1].
    A probe cannot see how a model behaves on future market data, so ``PaperTrader`` also refuses an entry when
    the probability it gets is outside [0, 1].
    """
    try:
        return _bundle_problem(bundle)
    except Exception as exc:     # anything odd enough to break the checks themselves is unusable
        return f"bundle could not be checked ({type(exc).__name__}: {exc})"


# Evidence levels for a saved ML filter, weakest first. Only the last one is "validated".
#  1. structurally valid: ``ml_bundle_problem`` accepts the bundle (it can run in the trader);
#  2. ML screening thresholds passed: ``useful`` is True and the report's own four figures pass
#     ``core.ml_filter.edge_check()`` (AUC, accepted-trade count, expectancy after costs). These are preliminary
#     screening thresholds computed by the same training run that saved the model. They are self-reported, can be
#     replaced together with the model, and are NOT evidence that a strategy is profitable or that the model
#     generalises;
#  3. independently verified: the figures were recomputed from recorded, independent validation data by a separate
#     procedure (``ml_independent_verification_problem``). No such procedure exists yet, so nothing reaches this
#     level and the approved account never uses an ML filter (fail closed).
ML_EVIDENCE_FIELDS = ("validation_auc", "validation_accepted_trades", "validation_expectancy_r_accepted",
                      "validation_expectancy_r_all")
_ML_RATE_FIELDS = ("validation_auc", "validation_expectancy_r_accepted", "validation_expectancy_r_all")


def _finite_number(v: Any) -> bool:
    """A finite real number (Python or numpy int/float). Booleans, non-numbers and values that cannot be represented
    as a float (a Python int beyond the float range raises OverflowError on conversion) are refused."""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        return False
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            return math.isfinite(float(v))
    except (OverflowError, TypeError, ValueError):
        return False


def _trade_count(v: Any) -> bool:
    """A non-negative integer (Python or numpy); booleans and floats, even 20.0, are refused."""
    try:
        return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) and int(v) >= 0
    except (OverflowError, TypeError, ValueError):
        return False


def _edge_check_thresholds(edge_check: Any) -> Dict[str, Any]:
    """``min_auc`` / ``min_trades`` defaults read from ``edge_check``'s signature, for explanations only.

    Missing, non-default or non-numeric parameters are simply left out, so a changed signature can never raise here
    or produce a made-up threshold. The decision itself is always ``edge_check()``'s return value."""
    import inspect
    try:
        params = inspect.signature(edge_check).parameters
    except (TypeError, ValueError):
        return {}
    found = {}
    for name in ("min_auc", "min_trades"):
        p = params.get(name)
        if p is not None and p.default is not inspect.Parameter.empty and _finite_number(p.default):
            found[name] = p.default
    return found


def _ml_evidence_problem(report: Any) -> Optional[str]:
    from core.ml_filter import edge_check
    if not isinstance(report, dict):
        return "report is not a dict"
    missing = [k for k in ML_EVIDENCE_FIELDS if k not in report]
    if missing:
        return "validation evidence missing: " + ", ".join(missing)
    bad = [k for k in _ML_RATE_FIELDS if not _finite_number(report[k])]
    if not _trade_count(report["validation_accepted_trades"]):
        bad.append("validation_accepted_trades (must be a non-negative integer)")
    if bad:
        return "validation evidence invalid (not a finite number of the right type): " + ", ".join(bad)
    auc, trades = float(report["validation_auc"]), int(report["validation_accepted_trades"])
    acc, all_ = float(report["validation_expectancy_r_accepted"]), float(report["validation_expectancy_r_all"])
    if not 0.0 <= auc <= 1.0:
        return f"validation evidence invalid: validation_auc {auc!r} is not between 0 and 1"
    try:
        passed = edge_check(auc, trades, acc, all_)
    except Exception as exc:
        return f"core.ml_filter.edge_check() raised {type(exc).__name__} on this evidence ({exc}); not accepted"
    if passed is True:
        return None
    t = _edge_check_thresholds(edge_check)           # explain with edge_check's own thresholds, where readable
    checks = [(acc > 0, f"validation_expectancy_r_accepted {acc:+.4f}R is not above 0"),
              (acc > all_, f"validation_expectancy_r_accepted {acc:+.4f}R is not above validation_expectancy_r_all "
                           f"{all_:+.4f}R")]
    if "min_auc" in t:
        checks.insert(0, (auc >= t["min_auc"], f"validation_auc {auc:.4f} < {t['min_auc']}"))
    if "min_trades" in t:
        checks.insert(1, (trades >= t["min_trades"], f"validation_accepted_trades {trades} < {t['min_trades']}"))
    failed = [msg for ok, msg in checks if not ok]
    if len(t) < 2:
        failed.append("its thresholds could not be read from its signature")
    return "validation evidence does not meet core.ml_filter.edge_check(): " + "; ".join(
        failed or [f"edge_check() returned {passed!r}"])


def ml_evidence_problem(report: Any) -> Optional[str]:
    """Why a report does not pass the ML screening thresholds with its own figures, or None if it does.

    Passing means only "ML screening thresholds passed (self-reported)": see the evidence levels above. The decision
    is ``core.ml_filter.edge_check()``, with its default thresholds, the function ``train_filter`` used to set
    ``useful``; nothing here re-states those thresholds. Before calling it, evidence edge_check would misread is
    refused: missing fields, booleans, strings, NaN, infinite or unrepresentable values, an AUC outside [0, 1], and a
    trade count that is not a non-negative integer. Valid numpy scalars become plain Python numbers for the call.
    Any exception while checking is reported as a problem (fail closed); it never escapes.
    """
    try:
        return _ml_evidence_problem(report)
    except Exception as exc:
        return f"validation evidence could not be checked ({type(exc).__name__}: {exc}); not accepted"


def ml_independent_verification_problem(bundle: Any) -> Optional[str]:
    """Why a bundle's evidence is not independently verified, or None if it is.

    Independent verification means recomputing the validation figures with a separate, reproducible procedure from
    recorded inputs: the model artifact hash, feature schema, training code revision, training and independent
    validation data identities and periods, model parameters and cost assumptions. A saved report records none of
    the data identities or the code revision, and its figures come from the training run itself, so they cannot be
    recomputed. No verifier exists yet, so this always returns a reason (fail closed). Local checksums alone would not
    change that: a model and its report can be replaced together.
    """
    return ("not independently verified: the report's figures are self-reported by the training run that saved the "
            "model, and no validation-provenance record exists to recompute them")


def ml_evidence_summary(bundle: Any) -> str:
    """Plain-language evidence level of a bundle, for display and reasons (never used to decide)."""
    if bundle is None:
        return "no saved model"
    problem = ml_bundle_problem(bundle)
    if problem is not None:
        return f"unusable ({problem})"
    report = bundle["report"]
    if report.get("useful") is not True:
        return "structurally valid; its report does not pass the ML screening thresholds (useful is not True)"
    evidence = ml_evidence_problem(report)
    if evidence is not None:
        return f"structurally valid; its report claims useful=True, but {evidence}"
    verification = ml_independent_verification_problem(bundle)
    if verification is not None:
        return ("passed the ML screening thresholds in its own report (self-reported; " + verification +
                "). Screening is not evidence of a profitable strategy")
    return "independently verified"


def _usable_state(bundle: Dict[str, Any]) -> str:
    """'validated' or 'unvalidated' for a bundle that ``ml_bundle_problem`` accepted (fail closed).
    'validated' needs all three: useful is True, the screening thresholds pass, and independent verification."""
    report = bundle["report"]
    if (report.get("useful") is True and ml_evidence_problem(report) is None
            and ml_independent_verification_problem(bundle) is None):
        return "validated"
    return "unvalidated"


def ml_bundle_status(bundle: Any) -> str:
    """'missing' (None), 'invalid' (unusable; see ``ml_bundle_problem``), 'validated' (usable and independently
    verified; see the evidence levels above; nothing can reach this yet) or 'unvalidated' (usable, everything else,
    including a report that passes the ML screening thresholds with its own figures)."""
    if bundle is None:
        return "missing"
    if ml_bundle_problem(bundle) is not None:
        return "invalid"
    return _usable_state(bundle)


@dataclass
class MLDecision:
    bundle: Optional[Dict[str, Any]]   # what to pass to PaperTrader (None = no ML)
    use_ml: bool                       # value for PaperSettings.use_ml
    status: str                        # "off", "validated" or "unvalidated"
    reason: str


def resolve_ml_bundle(mode: str, want_ml: bool, load_fn) -> MLDecision:
    """The single ML approval rule for every paper-trader construction path (Streamlit app and run_paper.py).

    - Not requested: no ML.
    - No model, an unreadable or incompatible one (``load_fn`` returns None or raises), or a malformed one:
      no ML.
    - An independently verified model ("validated"): used in either account. None exists yet.
    - Any other usable model, including one whose own report passes the ML screening thresholds: refused in the
      approved account; allowed in the experimental account, where it is labelled "unvalidated" and never
      presented as validated.
    ``PaperTrader`` re-checks the same rule, so a path that skips this function still cannot bypass it.
    """
    if mode not in MODES:
        raise ValueError(f"unknown paper mode {mode!r}; choose from {MODES}")
    if not want_ml:
        return MLDecision(None, False, "off", "ML filter not requested")
    try:
        bundle = load_fn()
    except Exception as exc:
        return MLDecision(None, False, "off", f"ML filter could not be loaded ({type(exc).__name__}: {exc})")
    if bundle is None:
        return MLDecision(None, False, "off", "no compatible ML model found")
    problem = ml_bundle_problem(bundle)
    if problem is not None:
        return MLDecision(None, False, "off", f"saved ML model is malformed or unusable ({problem}); not used")
    state = _usable_state(bundle)                                                    # same as ml_bundle_status
    if state == "validated":
        return MLDecision(bundle, True, "validated", "ML filter independently verified")
    summary = ml_evidence_summary(bundle)
    if mode == EXPERIMENTAL:
        return MLDecision(bundle, True, "unvalidated",
                          f"ML filter NOT validated ({summary}); used only because this is the experimental account")
    return MLDecision(None, False, "off", f"ML filter NOT validated ({summary}); not used in the approved account")


def paper_state_dir(state_root: str, mode: str) -> str:
    """Ledger folder for a paper mode. Experimental results never share a ledger with approved ones."""
    if mode not in MODES:
        raise ValueError(f"unknown paper mode {mode!r}; choose from {MODES}")
    return os.path.join(state_root, "paper" if mode == APPROVED else "paper_experimental")


def _num(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return math.nan


def v1_test_results(path: str = V1_TEST_REPORT) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """{strategy: {variant: {trades, expectancy_r, ci95_low_r, profit_factor, failed_criteria}}} from the
    v1 final-test report (decision cost scenario only). Empty if the report is missing or unreadable."""
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return out
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 16 or cells[0] != V1_COST_SCENARIO or cells[2] != "TEST" or "/" not in cells[1]:
            continue
        strategy, variant = cells[1].split("/", 1)
        try:
            trades = int(cells[3])
        except ValueError:
            continue
        out.setdefault(strategy, {})[variant] = {
            "trades": trades, "expectancy_r": _num(cells[4]), "ci95_low_r": _num(cells[5]),
            "profit_factor": _num(cells[6]), "failed_criteria": cells[15]}
    return out


@dataclass
class StrategyStatus:
    strategy: str
    approved: bool
    label: str              # "APPROVED" or "NOT APPROVED"
    summary: str
    approvals: List[Any] = field(default_factory=list)


def _fmt(v: float, spec: str) -> str:
    return "n/a" if v != v else format(v, spec)


def strategy_status(strategy: str, approvals: Optional[List[Any]] = None,
                    report_path: str = V1_TEST_REPORT) -> StrategyStatus:
    """Validation status of one app strategy ("auto" is reported as its own candidate)."""
    if approvals is None:
        from core.selection import load_approvals
        approvals = load_approvals()
    mine = [a for a in approvals if a.strategy == strategy]
    if mine:
        best = max(mine, key=lambda a: a.ci_low_r)
        return StrategyStatus(strategy, True, "APPROVED",
                              f"approved by {best.plan}/{best.run_id}: TEST lower bound {best.ci_low_r:+.3f}R on "
                              f"{best.trades} trades; regimes {best.regimes or 'none'}", mine)
    rows = v1_test_results(report_path).get(strategy, {})
    if not rows:
        return StrategyStatus(strategy, False, "NOT APPROVED",
                              "no validation record and no approval; not approved for paper entries")
    parts = []
    for variant, r in rows.items():
        verdict = "failed" if r["failed_criteria"] else "no approval"
        parts.append(f"{variant}: {verdict} ({r['trades']} trades, expectancy {_fmt(r['expectancy_r'], '+.3f')}R, "
                     f"profit factor {_fmt(r['profit_factor'], '.2f')})")
    return StrategyStatus(strategy, False, "NOT APPROVED",
                          "v1 final test (2025-01 to 2026-11, CoinEx-level costs): " + "; ".join(parts))


class ApprovalGate:
    """``entry_gate`` for ``PaperTrader`` in approved mode.

    Same rule as the forward engine's gate: the strategy that produced the entry signal must be the one
    ``core.selection`` approves for the pair's current causal regime. With no approvals at all the regime
    is not even computed.
    """

    def __init__(self, selector=None, regime_params=None):
        from core.regime import RegimeParams
        from core.selection import StrategySelector
        self.selector = selector if selector is not None else StrategySelector()
        self.regime_params = regime_params or RegimeParams(persistence=4)

    @property
    def has_approvals(self) -> bool:
        return bool(self.selector.approvals)

    def __call__(self, pair: str, last: pd.Series, df: pd.DataFrame) -> Tuple[bool, str]:
        name = str(last.get("strategy", "?"))
        if not self.selector.approvals:
            return False, (f"strategy '{name}' is not approved: no strategy has passed validation. "
                           "Approved mode takes no new entries (use the experimental account to test it)")
        from core.regime import detect
        reg = detect(df, self.regime_params).iloc[-1].to_dict()
        sel = self.selector.select(reg)
        if sel.strategy is None:
            return False, f"strategy '{name}' not approved here: {sel.reason}"
        if sel.strategy != name:
            return False, f"signal from '{name}' but the approved strategy for this regime is '{sel.strategy}'"
        return True, sel.reason
