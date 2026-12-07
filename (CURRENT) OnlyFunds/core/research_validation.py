"""RL5a: independent validation of the synthetic-only training cycle (research-only, offline).

**Independence:**
- The validator does not import the RL4a training module or ``core.stats``. It re-implements the declared evaluation
  protocol and the statistics itself, as a second implementation, and recomputes every number from scratch.
- **Its inputs:** the pre-registered spec in the RL3 register and the raw files of the pinned RL1 dataset. Its own
  CSV parser and fingerprint check read them.
- **Recorded metrics are claims to check.** Any trial or batch value that differs from the recomputation rejects the
  batch.

**Checks, per batch:**
1. **Engine state:** the engine is not under an integrity halt, and the RL3 register verifies.
2. **Spec:** each trial's spec hash is recomputed, and it was registered before it started.
3. **Data:** the dataset's raw files re-hash to the pinned fingerprint, through the declaration, the manifest chain
   and the CSV hashes, and the declaration says SYNTHETIC.
4. **Outcomes:** each outcome file's seal and returns hash are recomputed, and its trial, batch, spec hash and dataset
   match the register.
5. **Config provenance:** the outcome's config equals the declared protocol (``PROTOCOL``), and its config hash is
   recomputed.
6. **Causal split:**
   - training ends before the held-out window, separated by an embargo of at least one bar;
   - each feature is re-checked on truncated series;
   - preprocessing and the trade direction are re-derived from training rows only;
   - held-out prices are perturbed, and the fit must not change.
7. **Costs and baseline:**
   - the cost is positive and applied on every change and on the final exit (a cost-free recomputation must differ
     wherever positions change);
   - the baseline is buy and hold over the held-out window, with one entry and one exit cost.
8. **Returns:** held-out strategy and baseline returns recomputed with the validator's own code must equal the
   recorded series.
9. **Batch statistics:** population, DSR, block bootstrap, Holm and labels are recomputed and must equal
   ``evaluation.json``. Any claim of promotion or profitability eligibility rejects the batch.

**Code provenance:**
- **Recorded:** the SHA-256 of every implementation file (``core/research_engine/*.py``, ``core/stats/*.py``,
  ``core/research_*.py``, the validator included), plus Git HEAD, the branch and whether each file is committed.
- **Uncommitted work:** if any of them is untracked or modified, the status is ``VERIFIED_WORKING_TREE``, never
  ``VERIFIED_COMMITTED``. RL4a outcomes don't record code hashes, so the validator records them at validation time.
- **History:** a later run with different code writes a new record; the old one stays.

**No promotion:** synthetic data can never be promoted. ``promotion_decision`` always refuses, every record says
``eligible_for_promotion: false``, and there is no function that promotes.

Command line (manual; read-only apart from the write-once validation record):

    python -m core.research_validation [--state-dir DIR] validate --batch rl4a.planted.s7.n3000
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core import provenance as PV  # noqa: E402  (read-only reuse of the existing git helper)
from core.research_engine import candidates as C  # noqa: E402
from core.research_engine import orchestrator as O  # noqa: E402
from core.research_engine.jobs import OutputExists, shadow_task, write_once_bytes  # noqa: E402

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VALIDATION_DIR = "validation"
EULER_GAMMA = 0.5772156649015329
_N = NormalDist()
TOL = 1e-9
PROMOTION_REFUSAL = "Synthetic data can never be promoted; RL5a validates pipeline mechanics only."
EVIDENCE = ("RESEARCH-ONLY VALIDATION OF SYNTHETIC DATA: ineligible for profitability claims, confirmatory "
            "evidence and promotion.")
# The declared RL4a evaluation protocol, written out independently. A difference is a provenance failure.
PROTOCOL: Dict[str, Any] = {
    "train_fraction": 0.6, "embargo_bars": 50, "min_train_bars": 300, "min_test_bars": 300, "cost_per_side": 0.0015,
    "baseline": "buy_and_hold over the held-out window, entry and exit cost", "direction_grid": [1, -1],
    "causality_cuts": 4, "bootstrap": {"block_bars": 24, "n_boot": 2000, "seed": 20261107}, "holm_alpha": 0.05,
    "dsr_bar": 0.95,
}
IMPLEMENTATION_PATTERNS = ("core/research_engine/*.py", "core/stats/*.py", "core/research_*.py")


class ValidationFailure(Exception):
    pass


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def close_enough(a, b, tol=TOL) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close_enough(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close_enough(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
    return a == b


# ------------------------------------------------------------------------------------- provenance
def code_provenance() -> Dict[str, Any]:
    files = sorted({os.path.relpath(p, APP_ROOT).replace("\\", "/") for pat in IMPLEMENTATION_PATTERNS
                    for p in glob.glob(os.path.join(APP_ROOT, pat))})
    hashes = {f: sha(open(os.path.join(APP_ROOT, f), "rb").read().replace(b"\r\n", b"\n")) for f in files}
    try:
        g = PV.git_state()
    except Exception as e:  # git missing: provenance cannot be verified
        g = {"commit": None, "branch": None, "dirty": True, "dirty_files": [], "error": e.__class__.__name__}
    app_prefix = os.path.basename(APP_ROOT) + "/"
    dirty = [d.strip().strip('"') for d in g.get("dirty_files", [])]
    status = {}
    for f in files:
        full = app_prefix + f
        hit = any(full == d or (d.endswith("/") and full.startswith(d)) for d in dirty)
        status[f] = "uncommitted" if hit or g.get("commit") is None else "committed"
    return {"git_head": g.get("commit"), "branch": g.get("branch"), "files": hashes, "file_status": status,
            "all_committed": bool(g.get("commit")) and all(v == "committed" for v in status.values()),
            "validator_sha256": hashes.get("core/research_validation.py")}


def promotion_decision(_validation: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Always refuses: synthetic results are never promotable, whatever the validation status."""
    return {"allowed": False, "reason": PROMOTION_REFUSAL}


# ------------------------------------------------------------------------------------- raw dataset reading
def read_dataset(engine_root: str, dataset_id: str) -> Tuple[np.ndarray, np.ndarray, str, Dict[str, Any]]:
    d = os.path.join(engine_root, "datasets", dataset_id)
    try:
        decl_raw = open(os.path.join(d, "dataset.json"), "rb").read()
        decl = json.loads(decl_raw.decode("utf-8"))
    except (OSError, ValueError):
        raise ValidationFailure(f"dataset {dataset_id}: declaration unreadable")
    seqs = sorted(int(f[4:10]) for f in os.listdir(d) if f.startswith("seg-") and f.endswith(".manifest.json"))
    if seqs != list(range(1, len(seqs) + 1)) or not seqs:
        raise ValidationFailure(f"dataset {dataset_id}: segment manifests missing or misnumbered")
    prev, man_hashes, closes, times = sha(decl_raw), [], [], []
    for s in seqs:
        mraw = open(os.path.join(d, f"seg-{s:06d}.manifest.json"), "rb").read()
        man = json.loads(mraw.decode("utf-8"))
        if man.get("prev_manifest_sha256") != prev:
            raise ValidationFailure(f"dataset {dataset_id}: manifest chain broken at segment {s}")
        craw = open(os.path.join(d, f"seg-{s:06d}.csv"), "rb").read()
        if sha(craw) != man.get("csv_sha256"):
            raise ValidationFailure(f"dataset {dataset_id}: segment {s} data does not match its hash")
        lines = craw.decode("ascii").split("\n")
        if lines[0] != "created_at,open,high,low,close,volume" or lines[-1] != "":
            raise ValidationFailure(f"dataset {dataset_id}: segment {s} format")
        for line in lines[1:-1]:
            parts = line.split(",")
            times.append(int(parts[0]))
            closes.append(float(parts[4]))
        prev = sha(mraw)
        man_hashes.append(prev)
    fp = sha(canonical({"declaration_sha256": sha(decl_raw), "segments": man_hashes}).encode())
    return np.array(closes), np.array(times, dtype=np.int64), fp, decl


# ------------------------------------------------------------------------------------- independent protocol
def _feature(family: str, close: np.ndarray, p: Dict[str, Any]) -> np.ndarray:
    n, k = close.size, p.get("lookback")
    f = np.full(n, np.nan)
    if family == "momentum_sign":
        for t in range(k, n):
            f[t] = close[t] / close[t - k] - 1
    elif family == "mean_reversion_z":
        for t in range(k - 1, n):
            w = close[t + 1 - k:t + 1]
            mean = float(w.sum() / k)
            sd = math.sqrt(float(((w - mean) ** 2).sum()) / (k - 1))
            f[t] = (close[t] - mean) / sd if sd > 0 else np.nan
    elif family == "breakout":
        for t in range(k, n):
            f[t] = close[t] / close[t - k:t].max() - 1
    else:
        raise ValidationFailure(f"unknown family {family}")
    return f


def _net(pos: np.ndarray, rets: np.ndarray, cost: float) -> np.ndarray:
    out = np.empty(pos.size)
    prev = 0.0
    for i in range(pos.size):
        out[i] = pos[i] * rets[i] - cost * abs(pos[i] - prev)
        prev = pos[i]
    if pos.size:
        out[-1] -= cost * pos[-1]
    return out


def _fit(z_train: np.ndarray, next_train: np.ndarray, threshold: float, grid, cost: float) -> Dict[str, Any]:
    scores, best = {}, None
    for s in grid:
        pos = np.array([1.0 if np.isfinite(v) and s * v > threshold else 0.0 for v in z_train])
        scores[str(s)] = float(_net(pos, next_train, cost).mean())
        if best is None or scores[str(s)] > scores[str(best)]:
            best = s
    return {"direction": int(best), "threshold": float(threshold), "train_mean_net": scores[str(best)],
            "train_scores": scores}


def _moments(x: np.ndarray) -> Dict[str, float]:
    m = x.mean()
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / (x.size - 1))
    d = x - m
    m2 = float(np.mean(d ** 2))
    return {"n_obs": int(x.size), "sharpe": float(m / sd), "skew": float(np.mean(d ** 3) / m2 ** 1.5),
            "kurtosis": float(np.mean(d ** 4) / m2 ** 2)}


def recompute_trial(spec: Dict[str, Any], close: np.ndarray, times: np.ndarray,
                    protocol: Dict[str, Any] = PROTOCOL) -> Tuple[Dict[str, Any], List[str]]:
    """Independent recomputation of one trial, with the causal-split and cost/baseline checks."""
    problems: List[str] = []
    n = close.size
    n_train = int(math.floor(n * protocol["train_fraction"]))
    test_start = n_train + protocol["embargo_bars"]
    if not (protocol["embargo_bars"] >= 1 and n_train < test_start < n):
        raise ValidationFailure("split is not causal: training must end before an embargo and the held-out window")
    if times[n_train - 1] >= times[test_start]:
        raise ValidationFailure("split is not causal: training timestamps reach the held-out window")
    rets = np.concatenate([[np.nan], close[1:] / close[:-1] - 1])
    cost = float(protocol["cost_per_side"])
    if not cost > 0:
        raise ValidationFailure("the protocol must charge a positive cost per side")
    test_next = rets[test_start + 1:]
    baseline = _net(np.ones(test_next.size), test_next, cost)
    if not math.isclose(baseline.sum(), test_next.sum() - 2 * cost, rel_tol=0, abs_tol=1e-12):
        raise ValidationFailure("baseline is not buy-and-hold with one entry and one exit cost")
    fam, p = spec["family"], spec["params"]
    if fam == "random_control":
        pos = (np.random.default_rng(p["seed"]).random(test_next.size) < p["p_entry"]).astype(float)
        prep, fitted = None, {"direction": None, "threshold": None, "note": "control, not fitted"}
    else:
        f = _feature(fam, close, p)
        for c in sorted({n_train - 1, test_start, (test_start + n) // 2, n - 2}):
            part = _feature(fam, close[:c + 1], p)
            if not (np.array_equal(np.isnan(part), np.isnan(f[:c + 1])) and
                    np.allclose(part[~np.isnan(part)], f[:c + 1][~np.isnan(part)], rtol=0, atol=1e-12)):
                raise ValidationFailure(f"feature is not causal at bar {c}")
        ft = f[:n_train][np.isfinite(f[:n_train])]
        prep = {"mean": float(ft.mean()), "sd": float(ft.std(ddof=1))}
        z = (f - prep["mean"]) / prep["sd"]
        thr = float(p["z_entry"]) if fam == "mean_reversion_z" else 0.0
        fitted = _fit(z[:n_train - 1], rets[1:n_train], thr, protocol["direction_grid"], cost)
        # the fit must not depend on held-out prices
        shaken = close.copy()
        shaken[n_train:] *= np.exp(np.random.default_rng(1).normal(0, 0.05, n - n_train).cumsum())
        f2 = _feature(fam, shaken, p)
        ft2 = f2[:n_train][np.isfinite(f2[:n_train])]
        z2 = (f2 - ft2.mean()) / ft2.std(ddof=1)
        if _fit(z2[:n_train - 1], rets[1:n_train], thr, protocol["direction_grid"], cost) != fitted:
            raise ValidationFailure("the fit changes when held-out prices change (leakage)")
        zt = z[test_start:n - 1]
        pos = np.array([1.0 if np.isfinite(v) and fitted["direction"] * v > fitted["threshold"] else 0.0 for v in zt])
    net = _net(pos, test_next, cost)
    changes = int(np.abs(np.diff(np.concatenate([[0.0], pos]))).sum())
    if changes and np.allclose(net, _net(pos, test_next, 0.0), rtol=0, atol=0):
        raise ValidationFailure("costs were not applied to position changes")
    exposure = float(pos.mean())
    mom = None if exposure == 0 else _moments(net)
    rec = {"split": {"bars": n, "n_train": n_train, "embargo": protocol["embargo_bars"], "test_start": test_start,
                     "train_first_ms": int(times[0]), "train_last_ms": int(times[n_train - 1]),
                     "test_first_ms": int(times[test_start]), "test_last_ms": int(times[n - 1])},
           "preprocessing": prep, "fitted": fitted,
           "test": {"n_obs": int(net.size), "sharpe_per_bar": 0.0 if mom is None else mom["sharpe"],
                    "mean_net": float(net.mean()), "mean_baseline": float(baseline.mean()),
                    "mean_diff": float((net - baseline).mean()), "exposure": exposure,
                    "position_changes": changes, "no_exposure": exposure == 0.0},
           "moments": mom, "returns": {"strategy": [float(x) for x in net], "baseline": [float(x) for x in baseline]}}
    return rec, problems


# ------------------------------------------------------------------------------------- independent statistics
def _sr0(n: float, v: float) -> float:
    return math.sqrt(v) * ((1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n) + EULER_GAMMA * _N.inv_cdf(1 - 1 / (n * math.e)))


def _dsr(m: Dict[str, float], sr0: float) -> Tuple[float, float]:
    q = 1 - m["skew"] * m["sharpe"] + (m["kurtosis"] - 1) / 4 * m["sharpe"] ** 2
    z = (m["sharpe"] - sr0) * math.sqrt(m["n_obs"] - 1) / math.sqrt(q)
    return z, _N.cdf(z)


def _bootstrap(diff: np.ndarray, block: int, n_boot: int, seed: int) -> Dict[str, float]:
    ids = np.arange(diff.size) // block
    ub, inv = np.unique(ids, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(ub))
    cnts = np.bincount(inv, minlength=len(ub)).astype(float)
    draw = np.random.default_rng(seed).integers(0, len(ub), size=(n_boot, len(ub)))
    means = sums[draw].sum(axis=1) / cnts[draw].sum(axis=1)
    k = int((means <= 0).sum())
    return {"mean": float(diff.mean()), "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)), "p_one_sided_le_0": (1 + k) / (n_boot + 1)}


def _holm(p: Dict[str, float]) -> Dict[str, float]:
    order = sorted(p, key=lambda t: p[t])
    out, run, m = {}, 0.0, len(order)
    for i, t in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[t]))
        out[t] = run
    return out


# ------------------------------------------------------------------------------------- batch validation
def _read_sealed(path: str) -> Dict[str, Any]:
    rec = json.loads(open(path, "rb").read().decode("utf-8"))
    body = {k: v for k, v in rec.items() if k != "outcome_sha256"}
    if rec.get("outcome_sha256") != sha(canonical(body).encode()):
        raise ValidationFailure(f"{os.path.basename(path)}: seal does not match its content (altered)")
    if rec.get("status") == "ACCEPTED" and rec.get("returns_sha256") != sha(canonical(rec["returns"]).encode()):
        raise ValidationFailure(f"{os.path.basename(path)}: returns hash does not match (altered)")
    return rec


def _validate(root: str, batch_id: str) -> Tuple[str, Dict[str, Any]]:
    if O.halt_state(root) is not None:
        raise ValidationFailure("the research engine is under an integrity halt")
    reg = C.CandidateRegister(root)
    v = reg.verify()
    if not v["ok"]:
        raise ValidationFailure(f"candidate register fails verification: {v['problems'][:2]}")
    all_trials = reg.trials()
    trials = {t: tr for t, tr in all_trials.items() if tr["batch_id"] == batch_id}
    if not trials:
        raise ValidationFailure(f"no registered trials for batch {batch_id}")
    tdir = os.path.join(root, "training", batch_id)
    ev_path = os.path.join(tdir, "evaluation.json")
    if not os.path.exists(ev_path):
        raise ValidationFailure("the batch has no evaluation yet")
    ev = json.load(open(ev_path, encoding="utf-8"))
    for flag in ("eligible_for_profitability_claims", "eligible_for_promotion", "confirmatory_eligible"):
        if ev.get(flag) is not False:
            raise ValidationFailure(f"evaluation claims {flag} (altered or invalid)")
    if ev.get("status") != "EVALUATED":
        return "NOT_VALIDATED_INCOMPLETE_BATCH", {"evaluation_status": ev.get("status"),
                                                 "rejected": ev.get("rejected")}
    if ev.get("config") != PROTOCOL or ev.get("config_hash") != sha(canonical(PROTOCOL).encode()):
        raise ValidationFailure("evaluation config is not the declared protocol (config provenance)")

    datasets: Dict[str, Any] = {}
    recomputed: Dict[str, Dict[str, Any]] = {}

    def recompute(tid: str, tr: Dict[str, Any]) -> Dict[str, Any]:
        spec = tr["spec"]
        body = {k: spec[k] for k in ("family", "params", "dataset_id", "purpose", "decision_rule")}
        if sha(canonical(body).encode()) != tr["spec_hash"]:
            raise ValidationFailure(f"{tid}: spec hash does not match the registered spec")
        if tr["started_at"] is None or tr["started_at"] < tr["registered_at"]:
            raise ValidationFailure(f"{tid}: not started after its registration")
        if spec["dataset_id"] not in datasets:
            datasets[spec["dataset_id"]] = read_dataset(root, spec["dataset_id"])
        close, times, fp, decl = datasets[spec["dataset_id"]]
        if decl.get("role") != "SYNTHETIC" or decl.get("synthetic") is not True:
            raise ValidationFailure(f"{tid}: dataset is not SYNTHETIC")
        if fp != tr["dataset_fingerprint"]:
            raise ValidationFailure(f"{tid}: dataset files do not match the pinned fingerprint")
        out = _read_sealed(os.path.join(root, "training", tr["batch_id"], f"{tid}.outcome.json"))
        for key, want in (("trial_id", tid), ("batch_id", tr["batch_id"]), ("spec_hash", tr["spec_hash"]),
                          ("dataset_fingerprint", fp), ("status", "ACCEPTED")):
            if out.get(key) != want:
                raise ValidationFailure(f"{tid}: outcome {key} is {out.get(key)!r}, expected {want!r}")
        if out.get("config") != PROTOCOL or out.get("config_hash") != sha(canonical(PROTOCOL).encode()):
            raise ValidationFailure(f"{tid}: outcome config is not the declared protocol (config provenance)")
        mine, _ = recompute_trial(spec, close, times)
        for key in ("split", "preprocessing", "fitted", "test", "moments", "returns"):
            if not close_enough(out.get(key), mine[key]):
                raise ValidationFailure(f"{tid}: recorded {key} differs from the independent recomputation")
        res = tr["result"]
        if res is None or not close_enough(res["sharpe_per_bar"], mine["test"]["sharpe_per_bar"]) or \
                res["n_obs"] != mine["test"]["n_obs"]:
            raise ValidationFailure(f"{tid}: registered result differs from the independent recomputation")
        return mine

    for t in sorted(all_trials):  # the cumulative population: every member is recomputed, not just this batch
        recomputed[t] = recompute(t, all_trials[t])
    srs = np.array([recomputed[t]["test"]["sharpe_per_bar"] for t in sorted(recomputed)])
    var = float(np.var(srs, ddof=1))
    n = len(srs)
    if ev["population"]["n_trials"] != n:
        raise ValidationFailure(f"evaluation population has {ev['population']['n_trials']} trials, register has {n}")
    sr0 = _sr0(n, var)
    steps = {d[3]["step_ms"] for d in datasets.values()}
    if len(steps) != 1:
        raise ValidationFailure("population trials use different bar intervals")
    periods_per_year = 365 * 86_400_000 / steps.pop()
    series = {t: np.array(recomputed[t]["returns"]["strategy"]) for t in trials}
    sens = None
    if set(trials) == set(all_trials) and len({s.size for s in series.values()}) == 1 and \
            all(np.std(s) > 0 for s in series.values()):
        lam = np.linalg.eigvalsh(np.corrcoef(np.vstack([series[t] for t in sorted(series)])))
        sens = float(lam.sum() ** 2 / (lam ** 2).sum())
    pv, rows = {}, {}
    b = PROTOCOL["bootstrap"]
    for t in sorted(trials):
        r = recomputed[t]
        diff = np.array(r["returns"]["strategy"]) - np.array(r["returns"]["baseline"])
        boot = _bootstrap(diff, b["block_bars"], b["n_boot"], b["seed"])
        pv[t] = boot["p_one_sided_le_0"]
        dsr = None
        if r["moments"] is not None:
            z, d = _dsr(r["moments"], sr0)
            dsr = {"dsr": d, "z": z, "sr0": sr0, "sharpe": r["moments"]["sharpe"], "sensitivity": {}}
            if sens is not None and sens > 1:
                s0 = _sr0(sens, var)
                zz, dd = _dsr(r["moments"], s0)
                dsr["sensitivity"] = {"effective_n_participation_ratio": {
                    "n_trials": sens, "sr0": s0, "sr0_annual": s0 * math.sqrt(periods_per_year), "z": zz, "dsr": dd}}
        rows[t] = {"boot": boot, "dsr": dsr, "test": r["test"]}
    adj = _holm(pv)
    findings = {}
    for t, row in rows.items():
        claimed = ev["trials"].get(t)
        if claimed is None:
            raise ValidationFailure(f"{t}: missing from the evaluation")
        reasons = []
        if adj[t] > PROTOCOL["holm_alpha"]:
            reasons.append("holm")
        if row["boot"]["ci_low"] <= 0:
            reasons.append("bootstrap")
        if row["dsr"] is None or row["dsr"]["dsr"] < PROTOCOL["dsr_bar"]:
            reasons.append("dsr")
        if row["test"]["mean_net"] <= 0:
            reasons.append("mean")
        label = "SYNTHETIC_SIGNAL_DETECTED" if not reasons else "NO_SYNTHETIC_SIGNAL"
        checks = {"bootstrap_diff": close_enough(claimed["bootstrap_diff"], row["boot"]),
                  "holm_adjusted_p": close_enough(claimed["holm_adjusted_p"], adj[t]),
                  "dsr": close_enough(claimed["dsr"], row["dsr"]), "test": close_enough(claimed["test"], row["test"]),
                  "label": claimed["label"] == label}
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            raise ValidationFailure(f"{t}: evaluation {', '.join(bad)} differ from the independent recomputation")
        findings[t] = {"label": label, "holm_adjusted_p": adj[t], "dsr": None if row["dsr"] is None else row["dsr"]["dsr"],
                       "checks": sorted(checks)}
    return "RECOMPUTED", {"trials": findings, "population_n": n, "datasets_verified": sorted(datasets)}


def validate_batch(root: str, batch_id: str) -> Dict[str, Any]:
    root = os.path.abspath(root)
    prov = code_provenance()
    try:
        state, detail = _validate(root, batch_id)
    except (ValidationFailure, C.CandidateError, OSError, ValueError, KeyError, TypeError) as e:
        state, detail = "REJECTED", {"reason": f"{e.__class__.__name__}: {e}"}
    if state == "RECOMPUTED":
        status = "VERIFIED_COMMITTED" if prov["all_committed"] else "VERIFIED_WORKING_TREE"
    else:
        status = state
    rec = {"schema": 1, "kind": "rl5a_validation", "batch_id": batch_id, "status": status, "detail": detail,
           "research_only": True, "synthetic": True, "evidence": EVIDENCE,
           "eligible_for_profitability_claims": False, "eligible_for_promotion": False, "confirmatory_eligible": False,
           "promotion": promotion_decision(), "protocol": PROTOCOL, "protocol_hash": sha(canonical(PROTOCOL).encode()),
           "code_provenance": prov}
    key = sha(canonical({k: rec[k] for k in ("batch_id", "status", "detail", "protocol_hash")} |
                        {"files": prov["files"]}).encode())[:16]
    d = os.path.join(root, VALIDATION_DIR, batch_id)
    path = os.path.join(d, f"validation_{key}.json")
    os.makedirs(d, exist_ok=True)
    try:
        write_once_bytes(path, (json.dumps(json.loads(canonical(rec)), indent=1, sort_keys=True) + "\n").encode())
        write_once_bytes(os.path.join(d, f"validation_{key}.md"), _markdown(rec).encode("utf-8"))
        rec["written"] = True
    except OutputExists:
        rec["written"] = False  # an identical validation is already recorded
    rec["path"] = path
    return rec


def _markdown(rec: Dict[str, Any]) -> str:
    p = rec["code_provenance"]
    lines = [f"# RL5a validation: {rec['batch_id']}", "", f"**{rec['evidence']}**", "", f"Status: **{rec['status']}**.",
             f"Promotion: refused ({rec['promotion']['reason']})", "",
             f"Code: HEAD `{p['git_head']}` on `{p['branch']}`; all implementation files committed: "
             f"{p['all_committed']}.", ""]
    if "trials" in rec["detail"]:
        lines += ["| Trial | Label (recomputed) | Holm p | DSR |", "|---|---|---|---|"]
        for t, r in sorted(rec["detail"]["trials"].items()):
            lines.append(f"| {t} | {r['label']} | {r['holm_adjusted_p']:.4f} | "
                         f"{'n/a' if r['dsr'] is None else format(r['dsr'], '.3f')} |")
    else:
        lines.append(f"Detail: {json.dumps(rec['detail'])[:800]}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    shadow_task().strip_credentials(os.environ)
    ap = argparse.ArgumentParser(prog="research_validation", description="RL5a independent validation (synthetic)")
    ap.add_argument("--state-dir", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--batch", required=True)
    a = ap.parse_args(argv)
    root = os.path.abspath(a.state_dir) if a.state_dir else O.default_root()
    rec = validate_batch(root, a.batch)
    print(json.dumps({k: rec[k] for k in ("batch_id", "status", "detail", "promotion", "path", "written")} |
                     {"all_code_committed": rec["code_provenance"]["all_committed"]}, indent=1, sort_keys=True))
    return 0 if rec["status"].startswith("VERIFIED") else 2


if __name__ == "__main__":
    sys.exit(main())
