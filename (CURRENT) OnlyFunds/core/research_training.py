"""RL4a: synthetic offline train / evaluate / report cycle (research-only).

One reproducible cycle, built from the earlier batches:
1. **Data (RL1):** a pinned synthetic dataset, ``synthetic.rl4a.<world>.s<seed>.n<bars>``, from the predeclared
   ``FIXTURE`` parameters.
2. **Candidates (RL3):** a fixed, explicitly listed batch of 5 test specs (``fixed_specs``), registered before
   anything runs. There is no generator; that is decision D-21.
3. **Jobs (RL0):** one ``RL4A_TRAIN_EVAL`` job per trial, run by the RL0 orchestrator with this module's handler.
4. **Statistics (RL2):** per-bar Sharpe moments; the deflated Sharpe over the register's cumulative declared
   population; a block bootstrap of strategy-minus-baseline returns; Holm across the batch.
5. **Report:** write-once ``training/<batch>/evaluation.json`` and ``.md``.

**Training discipline (per trial):**
- **Split:** chronological. The first ``train_fraction`` of the bars is training, then an embargo of ``embargo_bars``,
  then the held-out test bars.
- **Causal features:** every feature uses only past and current prices. Before anything is fitted, the feature is
  recomputed on truncated series at several cut points; any difference means it used later bars, and the trial is
  rejected.
- **Preprocessing on training only:** standardisation (mean, sd) uses training rows only, and is re-verified from
  the training slice alone.
- **Fitting on training only:** the fit sees a ``TrainView`` (training features and next-bar returns, all within
  training) and chooses the trade direction. Held-out data sits in a ``HeldOut`` container that refuses any read
  until the fit is finished.
- **Evaluation:** long or flat positions are decided at the close of bar t and earn bar t+1's return. Costs of
  ``cost_per_side`` apply on every change of position, including the final exit. The test window starts flat.
- **Baseline:** buy and hold over the same held-out window, with an entry and an exit cost, declared before the run.

**Research-only, synthetic:** every output carries ``research_only: true`` and is ineligible for profitability
claims, confirmatory evidence and promotion. A "signal detected" label only means the pipeline found the planted
synthetic signal.

**Rejections are outcomes, not crashes:** leakage, insufficient data, an invalid split or a dataset that no longer
matches its pinned fingerprint is written as a REJECTED outcome, and the batch evaluation is then INCOMPLETE. Other
exceptions are left to RL0, which retries them.

Command line (manual only; nothing is scheduled):

    python -m core.research_training [--state-dir DIR] run-cycle --world planted --seed 7 --bars 3000
    python -m core.research_training [--state-dir DIR] status --world planted --seed 7 --bars 3000

Single-command offline self-training acceptance (train, independent validation, outcome), no network or prompts:

    python -m core.research_training --state-dir DIR self-train --world planted --seed 7 --bars 3000

``self-train``:
- **Explicit state only:** it needs an explicit ``--state-dir`` and refuses anything inside the app's ``state/``
  folder. It never uses the default.
- **Pause and halt first:** it refuses on an integrity halt (exit 13) or a pause (exit 12) before writing anything.
- **Then runs:** ``run-cycle`` unchanged, followed by the independent validator as a **separate process**
  (``python -m core.research_validation``; nothing from it is imported here).
- **Fails closed:** exit 0 only when the validator reports ``VERIFIED_*``. Any other result exits non-zero:
  rejected trials, an incomplete or pending evaluation, a validator rejection, an RL0 refusal, a lock or a mid-run
  halt. Repeating it creates no new trials and rewrites nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.research_engine import candidates as C  # noqa: E402
from core.research_engine import datasets as D  # noqa: E402
from core.research_engine import datasource as DS  # noqa: E402
from core.research_engine import orchestrator as O  # noqa: E402
from core.research_engine.jobs import (IntegrityError, OutputExists, canonical, sha256_bytes, shadow_task,  # noqa: E402
                                       utcnow, write_once_bytes)
from core.stats import DegenerateInput  # noqa: E402
from core.stats import bootstrap as SB  # noqa: E402
from core.stats import dsr as SD  # noqa: E402
from core.stats import multiple as SM  # noqa: E402

JOB_KIND = "RL4A_TRAIN_EVAL"
TRAINING_DIR = "training"
EVIDENCE = ("RESEARCH-ONLY, SYNTHETIC DATA: pipeline mechanics only. Ineligible for any profitability or "
            "performance claim, for confirmatory evidence and for promotion.")
FIXTURE = {"symbol": "SYNRLA", "interval": "1h", "sigma": 0.01, "beta": 0.004, "spread": 0.004}
CONFIG: Dict[str, Any] = {
    "train_fraction": 0.6,
    "embargo_bars": 50,
    "min_train_bars": 300,
    "min_test_bars": 300,
    "cost_per_side": 0.0015,
    "baseline": "buy_and_hold over the held-out window, entry and exit cost",
    "direction_grid": [1, -1],
    "causality_cuts": 4,
    "bootstrap": {"block_bars": 24, "n_boot": 2000, "seed": 20261107},
    "holm_alpha": 0.05,
    "dsr_bar": 0.95,
}
WORLDS = ("noise", "planted")


class Rejected(Exception):
    """A deterministic refusal of a trial (recorded as a REJECTED outcome)."""

    def __init__(self, kind: str, reason: str):
        self.kind, self.reason = kind, reason
        super().__init__(f"{kind}: {reason}")


class LeakageError(Rejected):
    def __init__(self, reason: str):
        super().__init__("LEAKAGE", reason)


def config_hash(config: Dict[str, Any]) -> str:
    return sha256_bytes(canonical(config).encode())


# ------------------------------------------------------------------------------------- fixed candidate specs
def fixed_specs(dataset_id: str) -> List[Dict[str, Any]]:
    """The explicitly listed RL4a test batch (not generated)."""
    rule = ("held-out mean(strategy - buy_and_hold) > 0 with Holm-adjusted block-bootstrap p <= 0.05 across the "
            "batch, bootstrap 95% lower bound > 0 and primary DSR >= 0.95; net of 0.15% per side")
    base = {"dataset_id": dataset_id, "purpose": "development", "decision_rule": rule}
    return [dict(base, family="momentum_sign", params={"lookback": 1}, statement="one-bar momentum (test family)"),
            dict(base, family="momentum_sign", params={"lookback": 24}, statement="24-bar momentum (test family)"),
            dict(base, family="mean_reversion_z", params={"lookback": 20, "z_entry": 1.5},
                 statement="20-bar z-score reversion (test family)"),
            dict(base, family="breakout", params={"lookback": 48}, statement="48-bar breakout (test family)"),
            dict(base, family="random_control", params={"p_entry": 0.05, "seed": 1},
                 statement="random-entry control"),
            ]


# ------------------------------------------------------------------------------------- causal features
def _windows(close: np.ndarray, lookback: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(close, lookback)


def feature_momentum(close: np.ndarray, params) -> np.ndarray:
    k = params["lookback"]
    f = np.full(close.size, np.nan)
    if close.size > k:
        f[k:] = close[k:] / close[:-k] - 1
    return f


def feature_mean_reversion(close: np.ndarray, params) -> np.ndarray:
    k = params["lookback"]
    f = np.full(close.size, np.nan)
    if close.size >= k:
        w = _windows(close, k)
        mu, sd = w.mean(axis=1), w.std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            f[k - 1:] = np.where(sd > 0, (close[k - 1:] - mu) / sd, np.nan)
    return f


def feature_breakout(close: np.ndarray, params) -> np.ndarray:
    k = params["lookback"]
    f = np.full(close.size, np.nan)
    if close.size > k:
        prior_high = _windows(close[:-1], k).max(axis=1)  # bars t-k .. t-1, never bar t or later
        f[k:] = close[k:] / prior_high - 1
    return f


FEATURES: Dict[str, Callable] = {"momentum_sign": feature_momentum, "mean_reversion_z": feature_mean_reversion,
                                 "breakout": feature_breakout}
THRESHOLDS = {"momentum_sign": lambda p: 0.0, "mean_reversion_z": lambda p: float(p["z_entry"]),
              "breakout": lambda p: 0.0}


# ------------------------------------------------------------------------------------- isolation helpers
class HeldOut:
    """Held-out arrays that cannot be read until training is finished."""

    def __init__(self, **arrays):
        self._arrays = {k: np.array(v, copy=True) for k, v in arrays.items()}
        self._open = False

    def unseal(self) -> None:
        self._open = True

    def get(self, name: str) -> np.ndarray:
        if not self._open:
            raise LeakageError(f"held-out '{name}' read before training finished")
        return self._arrays[name]


class TrainView:
    """Training rows only: standardised features and the next-bar returns, both inside the training window."""

    def __init__(self, z: np.ndarray, next_ret: np.ndarray, last_index: int):
        self.z, self.next_ret, self.last_index = np.array(z, copy=True), np.array(next_ret, copy=True), last_index


def check_causal(fn: Callable, close: np.ndarray, params, cuts: List[int]) -> None:
    full = fn(close, params)
    for c in cuts:
        part = fn(close[:c + 1], params)
        a, b = full[:c + 1], part
        same = a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and \
            np.allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=0, atol=1e-12)
        if not same:
            raise LeakageError(f"feature values up to bar {c} change when later bars are removed (uses future data)")


def fit_preprocessing(feature_train: np.ndarray) -> Dict[str, float]:
    x = feature_train[np.isfinite(feature_train)]
    if x.size < 30:
        raise Rejected("INSUFFICIENT_DATA", "fewer than 30 finite training feature values")
    sd = float(x.std(ddof=1))
    if not sd > 0:
        raise Rejected("DEGENERATE", "training feature has zero variance")
    return {"mean": float(x.mean()), "sd": sd}


def _net(pos: np.ndarray, rets: np.ndarray, cost: float, close_out: bool = True) -> np.ndarray:
    """pos[i] is held over rets[i]; starts flat; cost on every change and (optionally) on the final exit."""
    prev = np.concatenate([[0.0], pos[:-1]])
    net = pos * rets - cost * np.abs(pos - prev)
    if close_out and pos.size:
        net[-1] -= cost * pos[-1]
    return net


def fit_direction(view: TrainView, threshold: float, grid, cost: float) -> Dict[str, Any]:
    """Choose the trade direction that maximises mean net training return (ties: first in the grid)."""
    best, scores = None, {}
    for s in grid:
        pos = np.where(np.isfinite(view.z) & (s * view.z > threshold), 1.0, 0.0)
        score = float(_net(pos, view.next_ret, cost).mean())
        scores[str(s)] = score
        if best is None or score > scores[str(best)]:
            best = s
    return {"direction": int(best), "threshold": float(threshold), "train_mean_net": scores[str(best)],
            "train_scores": scores}


# ------------------------------------------------------------------------------------- one trial
def train_and_evaluate(spec: Dict[str, Any], close: np.ndarray, open_ms: np.ndarray, config: Dict[str, Any] = CONFIG,
                       features: Optional[Dict[str, Callable]] = None, fit_fn: Callable = fit_direction,
                       preprocess_fn: Callable = fit_preprocessing) -> Dict[str, Any]:
    feats = FEATURES if features is None else features
    close = np.asarray(close, dtype=float)
    n = close.size
    n_train = int(math.floor(n * config["train_fraction"]))
    embargo = int(config["embargo_bars"])
    test_start = n_train + embargo
    if not 0 < config["train_fraction"] < 1 or embargo < 1 or test_start <= n_train:
        raise Rejected("INVALID_SPLIT", "the training and held-out windows must be ordered and separated by an "
                                        "embargo of at least one bar")
    if n_train < config["min_train_bars"] or n - test_start < config["min_test_bars"]:
        raise Rejected("INSUFFICIENT_DATA", f"{n} bars give {n_train} training and {max(0, n - test_start)} held-out "
                                            f"bars (need {config['min_train_bars']} and {config['min_test_bars']})")
    rets = np.empty(n)
    rets[0] = np.nan
    rets[1:] = close[1:] / close[:-1] - 1
    if not np.all(np.isfinite(rets[1:])):
        raise Rejected("MALFORMED", "non-finite returns")
    family, params = spec["family"], spec["params"]
    cost = float(config["cost_per_side"])
    # held-out: next-bar returns for positions decided at bars test_start .. n-2
    test_next = rets[test_start + 1:]
    baseline = _net(np.ones(test_next.size), test_next, cost)
    if family == "random_control":
        pos_test = (np.random.default_rng(params["seed"]).random(test_next.size) < params["p_entry"]).astype(float)
        fitted, prep, z_test = {"direction": None, "threshold": None, "note": "control, not fitted"}, None, None
    else:
        fn = feats[family]
        cuts = sorted({n_train - 1, test_start, (test_start + n) // 2, n - 2})[:config["causality_cuts"]]
        check_causal(fn, close, params, cuts)
        f = fn(close, params)
        prep = preprocess_fn(f[:n_train])
        reference = fit_preprocessing(f[:n_train])
        if prep != reference:
            raise LeakageError("preprocessing parameters cannot be reproduced from the training rows alone")
        z = (f - prep["mean"]) / prep["sd"]
        held = HeldOut(z=z[test_start:n - 1])
        view = TrainView(z[:n_train - 1], rets[1:n_train], last_index=n_train - 1)  # all labels inside training
        fitted = fit_fn(view, THRESHOLDS[family](params), config["direction_grid"], cost)
        held.unseal()
        z_test = held.get("z")
        pos_test = np.where(np.isfinite(z_test) & (fitted["direction"] * z_test > fitted["threshold"]), 1.0, 0.0)
    net = _net(pos_test, test_next, cost)
    if not (np.all(np.isfinite(net)) and np.all(np.isfinite(baseline))):
        raise Rejected("MALFORMED", "non-finite evaluation returns")
    exposure = float(pos_test.mean())
    if exposure == 0.0:
        moments, sharpe = None, 0.0
    else:
        try:
            m = SD.sharpe_moments(net)
        except DegenerateInput as e:
            raise Rejected("DEGENERATE", str(e))
        moments = {"n_obs": m.n_obs, "sharpe": m.sharpe, "skew": m.skew, "kurtosis": m.kurtosis}
        sharpe = m.sharpe
    returns = {"strategy": [float(x) for x in net], "baseline": [float(x) for x in baseline]}
    return {"status": "ACCEPTED", "family": family, "params": params,
            "split": {"bars": n, "n_train": n_train, "embargo": embargo, "test_start": test_start,
                      "train_first_ms": int(open_ms[0]), "train_last_ms": int(open_ms[n_train - 1]),
                      "test_first_ms": int(open_ms[test_start]), "test_last_ms": int(open_ms[n - 1])},
            "preprocessing": prep, "fitted": fitted,
            "test": {"n_obs": int(net.size), "sharpe_per_bar": float(sharpe), "mean_net": float(net.mean()),
                     "mean_baseline": float(baseline.mean()), "mean_diff": float((net - baseline).mean()),
                     "exposure": exposure, "position_changes": int(np.abs(np.diff(np.concatenate([[0.0], pos_test]))).sum()),
                     "no_exposure": exposure == 0.0},
            "moments": moments, "returns": returns, "returns_sha256": sha256_bytes(canonical(returns).encode())}


# ------------------------------------------------------------------------------------- RL0 handler
def _batch_dir(root: str, batch_id: str) -> str:
    return os.path.join(root, TRAINING_DIR, batch_id)


def _outcome_path(root, batch_id, trial_id) -> str:
    return os.path.join(_batch_dir(root, batch_id), f"{trial_id}.outcome.json")


def _seal(body: Dict[str, Any]) -> bytes:
    return (canonical(dict(body, outcome_sha256=sha256_bytes(canonical(body).encode()))) + "\n").encode()


def read_outcome(path: str, trial_id: str) -> Dict[str, Any]:
    try:
        rec = json.loads(open(path, "rb").read().decode("utf-8"))
        body = {k: v for k, v in rec.items() if k != "outcome_sha256"}
        ok = rec.get("trial_id") == trial_id and rec.get("outcome_sha256") == sha256_bytes(canonical(body).encode())
        if ok and rec.get("status") == "ACCEPTED":
            ok = rec["returns_sha256"] == sha256_bytes(canonical(rec["returns"]).encode())
    except (OSError, ValueError, KeyError, TypeError):
        ok = False
    if not ok:
        raise IntegrityError([f"training outcome for {trial_id} is not valid"])
    return rec


def make_handler(root: str, config: Dict[str, Any] = CONFIG, **pipeline_kw):
    """RL0 handler for ``RL4A_TRAIN_EVAL`` jobs (params: trial_id). Idempotent: a retried job reuses the written
    outcome and never records a second result."""
    def handler(ctx):
        tid = ctx.params["trial_id"]
        reg = C.CandidateRegister(root)
        tr = reg.trials().get(tid)
        if tr is None:
            raise IntegrityError([f"job for unregistered trial {tid}"])
        path = _outcome_path(root, tr["batch_id"], tid)
        if os.path.lexists(path):
            out = read_outcome(path, tid)
        else:
            reg.start_trial(tid, now=ctx.now())
            spec = tr["spec"]
            body = {"schema": 1, "kind": "rl4a_trial_outcome", "trial_id": tid, "batch_id": tr["batch_id"],
                    "spec_hash": tr["spec_hash"], "dataset_id": spec["dataset_id"],
                    "dataset_fingerprint": tr["dataset_fingerprint"], "config": config,
                    "config_hash": config_hash(config), "research_only": True, "evidence": EVIDENCE,
                    "eligible_for_profitability_claims": False, "eligible_for_promotion": False,
                    "confirmatory_eligible": False}
            try:
                ld = D.DatasetStore(root).load(spec["dataset_id"], spec["purpose"],
                                               expect_fingerprint=tr["dataset_fingerprint"])
                result = train_and_evaluate(spec, ld.frame["Close"].to_numpy(float),
                                            ld.frame["created_at"].to_numpy("int64"), config, **pipeline_kw)
            except D.DatasetError as e:
                result = {"status": "REJECTED", "rejection": {"kind": e.__class__.__name__, "reason": str(e)[:500]}}
            except Rejected as e:
                result = {"status": "REJECTED", "rejection": {"kind": e.kind, "reason": e.reason[:500]}}
            data = _seal(dict(body, **result))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            try:
                write_once_bytes(path, data)
            except OutputExists:
                pass
            out = read_outcome(path, tid)
        if out["status"] == "ACCEPTED":
            tr = reg.trials()[tid]
            if tr["result"] is None:
                reg.record_result(tid, out["test"]["sharpe_per_bar"], out["test"]["n_obs"], out["dataset_fingerprint"],
                                  summary={"outcome_sha256": out["outcome_sha256"],
                                           "mean_diff": out["test"]["mean_diff"]}, now=ctx.now())
            elif tr["result"]["summary"].get("outcome_sha256") != out["outcome_sha256"]:
                raise IntegrityError([f"{tid}: recorded result does not match the written outcome"])
        return {"trial_id": tid, "status": out["status"], "outcome_sha256": out["outcome_sha256"]}
    return handler


# ------------------------------------------------------------------------------------- batch evaluation
def evaluate_batch(root: str, batch_id: str, config: Dict[str, Any] = CONFIG) -> Dict[str, Any]:
    """Write the batch evaluation once every trial has an outcome. Returns its status (and path when written)."""
    d = _batch_dir(root, batch_id)
    path = os.path.join(d, "evaluation.json")
    if os.path.lexists(path):
        return {"status": "EXISTS", "path": path, "evaluation": json.loads(open(path, encoding="utf-8").read())}
    reg = C.CandidateRegister(root)
    trials = {t: tr for t, tr in reg.trials().items() if tr["batch_id"] == batch_id}
    if not trials:
        return {"status": "NO_SUCH_BATCH"}
    outcomes = {}
    for t in sorted(trials):
        p = _outcome_path(root, batch_id, t)
        if not os.path.lexists(p):
            return {"status": "PENDING", "missing": t}
        outcomes[t] = read_outcome(p, t)
    rejected = {t: o["rejection"] for t, o in outcomes.items() if o["status"] != "ACCEPTED"}
    ev: Dict[str, Any] = {"schema": 1, "kind": "rl4a_batch_evaluation", "batch_id": batch_id, "research_only": True,
                          "evidence": EVIDENCE, "eligible_for_profitability_claims": False,
                          "eligible_for_promotion": False, "confirmatory_eligible": False,
                          "config": config, "config_hash": config_hash(config),
                          "dataset_fingerprints": sorted({o["dataset_fingerprint"] for o in outcomes.values()})}
    if rejected:
        ev.update(status="INCOMPLETE_REJECTED_TRIALS", rejected=rejected,
                  note="no statistics are computed while any registered trial was rejected; register a new batch")
    else:
        try:
            kw = reg.population_kwargs("rl4a synthetic cumulative register population")
        except C.PopulationIncomplete as e:
            return {"status": "PENDING_POPULATION", "reason": str(e)}
        pop = SD.TrialPopulation(**kw)
        series = {t: np.array(o["returns"]["strategy"]) for t, o in outcomes.items()}
        sens, sens_note = {}, None
        lens = {v.size for v in series.values()}
        if set(kw["sharpe_by_trial"]) == set(series) and len(lens) == 1 and \
                all(np.std(v) > 0 for v in series.values()):
            sens = {"effective_n_participation_ratio":
                    SD.effective_trials_participation_ratio(np.corrcoef(np.vstack([series[t] for t in sorted(series)])))}
        else:
            sens_note = "effective-N sensitivity not computed (population spans other batches or flat series)"
        b = config["bootstrap"]
        per, pvals = {}, {}
        for t, o in outcomes.items():
            diff = np.array(o["returns"]["strategy"]) - np.array(o["returns"]["baseline"])
            boot = SB.grouped_block_bootstrap_mean(diff, np.arange(diff.size) // b["block_bars"], b["n_boot"], b["seed"])
            pvals[t] = boot.p_one_sided_le_0
            dsr = None
            if o["moments"] is not None:
                m = o["moments"]
                r = SD.deflated_sharpe(pop, t, SD.SharpeMoments(m["n_obs"], m["sharpe"], m["skew"], m["kurtosis"]),
                                       sensitivity_n={k: v for k, v in sens.items() if v > 1})
                dsr = {"dsr": r.dsr, "z": r.z, "sr0": r.sr0, "sharpe": r.sharpe, "sensitivity": r.sensitivity}
            per[t] = {"family": o["family"], "params": o["params"], "fitted": o["fitted"], "test": o["test"],
                      "bootstrap_diff": {"mean": boot.estimate, "ci_low": boot.ci_low, "ci_high": boot.ci_high,
                                         "p_one_sided_le_0": boot.p_one_sided_le_0},
                      "dsr": dsr, "outcome_sha256": o["outcome_sha256"]}
        holm = SM.holm_decisions(f"rl4a batch {batch_id}", pvals, config["holm_alpha"])
        for t, row in per.items():
            reasons = []
            if not holm.rejected[t]:
                reasons.append(f"Holm-adjusted p {holm.adjusted[t]:.4f} > {config['holm_alpha']}")
            if row["bootstrap_diff"]["ci_low"] <= 0:
                reasons.append("bootstrap lower bound of mean(strategy - baseline) <= 0")
            if row["dsr"] is None:
                reasons.append("no exposure on held-out bars")
            elif row["dsr"]["dsr"] < config["dsr_bar"]:
                reasons.append(f"primary DSR {row['dsr']['dsr']:.3f} < {config['dsr_bar']}")
            if row["test"]["mean_net"] <= 0:
                reasons.append("mean net held-out return <= 0")
            row["holm_adjusted_p"] = holm.adjusted[t]
            row["label"] = "SYNTHETIC_SIGNAL_DETECTED" if not reasons else "NO_SYNTHETIC_SIGNAL"
            row["reasons"] = reasons or ["all predeclared checks met on synthetic data"]
        ev.update(status="EVALUATED", population={"name": pop.name, "n_trials": pop.n, "fingerprint": pop.fingerprint,
                                                  "source": pop.source}, sensitivity_note=sens_note,
                  holm={"family": holm.family, "alpha": holm.alpha, "family_size": holm.family_size}, trials=per)
    data = (json.dumps(json.loads(canonical(ev)), indent=1, sort_keys=True) + "\n").encode()
    os.makedirs(d, exist_ok=True)
    try:
        write_once_bytes(path, data)
        write_once_bytes(os.path.join(d, "evaluation.md"), _markdown(ev).encode("utf-8"))
    except OutputExists:
        return {"status": "EXISTS", "path": path, "evaluation": json.loads(open(path, encoding="utf-8").read())}
    return {"status": ev["status"], "path": path, "evaluation": ev}


def _markdown(ev: Dict[str, Any]) -> str:
    lines = [f"# RL4a synthetic evaluation: {ev['batch_id']}", "", f"**{ev['evidence']}**", "",
             f"Status: {ev['status']}. Config hash `{ev['config_hash'][:16]}`.", ""]
    if ev["status"] == "EVALUATED":
        lines += [f"Population: {ev['population']['n_trials']} registered trials (cumulative, retests included).", "",
                  "| Trial | Family | Held-out mean diff | Holm p | DSR | Label |", "|---|---|---|---|---|---|"]
        for t, r in sorted(ev["trials"].items()):
            dsr = "n/a" if r["dsr"] is None else f"{r['dsr']['dsr']:.3f}"
            lines.append(f"| {t} | {r['family']} {r['params']} | {r['bootstrap_diff']['mean']:.6f} | "
                         f"{r['holm_adjusted_p']:.4f} | {dsr} | {r['label']} |")
    else:
        lines += ["Rejected trials:", ""] + [f"- {t}: {r['kind']}: {r['reason']}" for t, r in ev["rejected"].items()]
    lines += ["", "Labels describe synthetic pipeline checks only. Nothing here is a strategy result."]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------- the cycle
def names(world: str, seed: int, bars: int):
    return f"synthetic.rl4a.{world}.s{seed}.n{bars}", f"rl4a.{world}.s{seed}.n{bars}"


def prepare(root: str, world: str, seed: int, bars: int, now=None):
    if world not in WORLDS:
        raise ValueError(f"world must be one of {WORLDS}")
    if isinstance(bars, bool) or not isinstance(bars, int) or not 500 <= bars <= 200_000:
        raise ValueError("bars must be an integer between 500 and 200000")
    now = now or utcnow()
    dataset_id, batch_id = names(world, seed, bars)
    store = D.DatasetStore(root)
    src = DS.SyntheticSource(FIXTURE["symbol"], FIXTURE["interval"], seed=seed, world=world, sigma=FIXTURE["sigma"],
                             beta=FIXTURE["beta"], spread=FIXTURE["spread"])
    store.declare(dataset_id, src, now=now)
    store.append_segment(dataset_id, src, 0, bars, now=now)  # idempotent on reruns
    trials = C.CandidateRegister(root).register_batch(batch_id, fixed_specs(dataset_id), now=now)
    return dataset_id, batch_id, [t["trial_id"] for t in trials]


def run_cycle(root: str, world: str, seed: int, bars: int, now_fn=None, config: Dict[str, Any] = CONFIG,
              **pipeline_kw) -> Dict[str, Any]:
    now_fn = now_fn or utcnow
    dataset_id, batch_id, trial_ids = prepare(root, world, seed, bars, now=now_fn())
    plan = [{"kind": JOB_KIND, "params": {"trial_id": t}, "key": f"{batch_id}:{t}"} for t in trial_ids]
    res = O.Orchestrator(root, handlers={JOB_KIND: make_handler(root, config, **pipeline_kw)},
                         now_fn=now_fn).run_cycle(plan)
    out = {"dataset_id": dataset_id, "batch_id": batch_id, "trials": trial_ids, "cycle_status": res["status"],
           "exit_code": res["exit_code"], "research_only": True}
    if res["exit_code"] == O.EXIT_OK:
        ev = evaluate_batch(root, batch_id, config)
        out.update(evaluation_status=ev["status"], evaluation_path=ev.get("path"))
    return out


APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXIT_NOT_VERIFIED = 2
VALIDATOR_MODULE = "core.research_validation"


def self_train(root: str, world: str = "planted", seed: int = 7, bars: int = 3000, now_fn=None,
               python: Optional[str] = None, **pipeline_kw) -> Dict[str, Any]:
    """Train and evaluate (RL0-RL4a), then validate in a separate process (RL5a). Fails closed."""
    root = os.path.abspath(root)
    out: Dict[str, Any] = {"command": "self-train", "state_dir": root, "research_only": True,
                           "promotion": "refused: synthetic data can never be promoted", "exit_code": O.EXIT_REFUSED}
    real_state = os.path.join(APP_DIR, "state")
    if os.path.normcase(root) == os.path.normcase(real_state) or             os.path.normcase(root).startswith(os.path.normcase(real_state) + os.sep):
        return dict(out, status="REFUSED", reason="self-train needs an isolated state folder outside the app's state/")
    if O.halt_state(root) is not None:
        return dict(out, status="REFUSED_HALTED", exit_code=O.EXIT_HALTED, reason="integrity halt active; nothing done")
    if O.pause_state(root) is not None:
        return dict(out, status="REFUSED_PAUSED", exit_code=O.EXIT_PAUSED, reason="paused; nothing done")
    cyc = run_cycle(root, world, seed, bars, now_fn=now_fn, **pipeline_kw)
    out.update(batch_id=cyc["batch_id"], cycle_status=cyc["cycle_status"], evaluation_status=cyc.get("evaluation_status"))
    if cyc["exit_code"] != O.EXIT_OK:
        return dict(out, status="FAILED_CYCLE", exit_code=cyc["exit_code"], reason=f"RL0 cycle: {cyc['cycle_status']}")
    ev_path = os.path.join(_batch_dir(root, cyc["batch_id"]), "evaluation.json")
    ev_status = json.load(open(ev_path, encoding="utf-8"))["status"] if os.path.exists(ev_path) else None
    if ev_status != "EVALUATED":
        return dict(out, status="FAILED_EVALUATION", exit_code=EXIT_NOT_VERIFIED,
                    reason=f"evaluation status {ev_status or cyc.get('evaluation_status')}; nothing to validate")
    proc = subprocess.run([python or sys.executable, "-m", VALIDATOR_MODULE, "--state-dir", root, "validate",
                           "--batch", cyc["batch_id"]], cwd=APP_DIR, capture_output=True, text=True, timeout=1800)
    try:
        val = json.loads(proc.stdout)
    except ValueError:
        return dict(out, status="FAILED_VALIDATION", exit_code=EXIT_NOT_VERIFIED,
                    reason=f"validator exit {proc.returncode} without a result: {proc.stderr[-300:]}")
    out.update(validation_status=val.get("status"), validation_record=val.get("path"),
               validation_written=val.get("written"), all_code_committed=val.get("all_code_committed"),
               labels={t: r.get("label") for t, r in (val.get("detail", {}).get("trials") or {}).items()})
    if proc.returncode != 0 or not str(val.get("status", "")).startswith("VERIFIED"):
        return dict(out, status="FAILED_VALIDATION", exit_code=EXIT_NOT_VERIFIED,
                    reason=str(val.get("detail", {}).get("reason") or val.get("status")))
    return dict(out, status="SELF_TRAIN_" + val["status"], exit_code=O.EXIT_OK)


def main(argv=None) -> int:
    removed = shadow_task().strip_credentials(os.environ)
    p = argparse.ArgumentParser(prog="research_training", description="RL4a synthetic train/evaluate (research only)")
    p.add_argument("--state-dir", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run-cycle", "status"):
        s = sub.add_parser(name)
        s.add_argument("--world", choices=WORLDS, default="planted")
        s.add_argument("--seed", type=int, default=7)
        s.add_argument("--bars", type=int, default=3000)
    st = sub.add_parser("self-train", help="train, validate independently and report (needs --state-dir)")
    st.add_argument("--world", choices=WORLDS, default="planted")
    st.add_argument("--seed", type=int, default=7)
    st.add_argument("--bars", type=int, default=3000)
    a = p.parse_args(argv)
    if a.cmd == "self-train":
        if not a.state_dir:
            print(json.dumps({"status": "REFUSED", "reason": "self-train needs an explicit --state-dir"}))
            return O.EXIT_REFUSED
        try:
            out = self_train(a.state_dir, a.world, a.seed, a.bars)
        except (ValueError, C.CandidateError, D.DatasetError) as e:
            out = {"status": "REFUSED", "exit_code": O.EXIT_REFUSED, "reason": f"{e.__class__.__name__}: {e}"}
        out["credential_variables_removed"] = len(removed)
        print(json.dumps(out, indent=1, sort_keys=True))
        return out["exit_code"]
    root = os.path.abspath(a.state_dir) if a.state_dir else O.default_root()
    try:
        if a.cmd == "run-cycle":
            out = run_cycle(root, a.world, a.seed, a.bars)
            out["credential_variables_removed"] = len(removed)
            print(json.dumps(out, indent=1, sort_keys=True))
            return out["exit_code"]
        _, batch_id = names(a.world, a.seed, a.bars)
        path = os.path.join(_batch_dir(root, batch_id), "evaluation.json")
        ev = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None
        print(json.dumps({"batch_id": batch_id, "evaluation": ev and {
            "status": ev["status"], "labels": {t: r["label"] for t, r in (ev.get("trials") or {}).items()}}},
            indent=1, sort_keys=True))
        return O.EXIT_OK
    except (ValueError, C.CandidateError, D.DatasetError) as e:
        print(json.dumps({"status": "REFUSED", "error": f"{e.__class__.__name__}: {e}"}))
        return O.EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
