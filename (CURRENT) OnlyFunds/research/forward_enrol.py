"""I8-lite: locked forward enrolment of existing strategies, a static equal-risk ensemble and baselines.

RESEARCH ONLY and paper only. No orders, no keys, no capital, no exchange connection and no network code: market
data comes only from the snapshots the frozen shadow tracker already downloads. Live trading stays locked and
nothing here promotes a strategy, changes a risk limit or changes a statistical gate.

    python research/forward_enrol.py draft  --out FILE [--specialist SOURCE:TRIAL | XR-ID ...] [--ensemble ARM ...]
    python research/forward_enrol.py lock   --draft FILE --decisions FILE      (registers and locks the study)
    python research/forward_enrol.py run                                       (ingest + update: the daily command)
    python research/forward_enrol.py ingest | update | verify | report | status | recover | finalise
    every command takes [--state DIR] [--registry DIR] [--shadow DIR]

**The study.** One versioned, preregistered FORWARD study in the unified registry (``experiment_registry.py``):
a protocol entry, a study entry (the lock) and one FORWARD experiment per arm, all registered before any of its
observations exists. The study manifest fixes the arms with their exact parameters and fingerprints, the candidate
selection rule, the data universe, costs and risk limits (the frozen Conservative book of ``FROZEN.json``), the
account simulators (``research/portfolio.py::simulate`` and its bit-identical fast path
``auto_explore.simulate_fast``), the SHA-256 of every implementing file, the market-time rules, the evidence rules,
the baselines, the financial reporting definitions, the evaluation schedule and the protocol identity. A
``lock`` needs a decisions file in which the owner approves exactly that draft (its SHA-256) and its arm list.

**Arms.** ``specialist``: an exploration trial (``auto_explore`` family and parameters, checked against its record
in the unified registry; a legacy trial is only EXPLORATORY evidence and passing no gate is recorded as such),
signals from ``auto_explore.Evaluator.signals``, book ``simulate_fast`` exactly as the exploration scored it.
``frozen``: T50 or RS3, signals ``round1.signals`` and book ``forward_shadow.portfolio_book`` (the frozen code,
called unchanged). ``ensemble``: static equal-risk: each member runs its own unchanged book on an equal share of
the capital (every book risks 0.5% of its own equity per trade, so equal capital is an equal risk budget); never
rebalanced, never learned. ``baseline``: cash, and buy-and-hold of BTC and of the equal-weighted main coins at
the account's gross exposure cap (30%), bought at the first open with the same fee and slippage.

**Time.** The lock is the registry clock at registration. ``observations_from`` is the first 00:00 UTC strictly
after it. A daily bar (open time D) closes at D + 1 day and is a forward observation only if it closes after the
lock; the first decision is at the close of the bar that closes at ``observations_from`` and the first fill at the
next open. Bars closing at or before the lock (pinned once, at the lock, from the latest snapshot) are read only
to compute indicators: no decision, fill, P&L or statistic is ever dated before the first decision bar. The
existing forward shadows keep their own history and rules; none of their records is imported, and no bar of the
explored 2019-24 or consumed 2025-26 windows is ever an observation of this study.

**Evidence.** Snapshots come from one folder only: the draft names it, the lock refuses any other and pins it in
the lock intent with the warm-up (an interrupted lock completes only on that folder) and in the registered
manifest, and ``ingest`` refuses any folder that does not resolve to it before reading a snapshot or touching the
ledger. ``ingest`` appends bars from a verified snapshot (run status ok, every file's SHA-256 equal to the
run's record) to an append-only, hash-chained ledger: complete bars only (closed before the snapshot was taken),
each (symbol, day) once, in day order. A later snapshot that differs from a recorded bar is logged as a REVISION
and the first record is kept; a bar older than the last one recorded for its coin is refused (LATE_BAR); nothing
is ever rewritten. Data gaps are recorded, never repaired: a study coin absent from a snapshot (SYMBOL_MISSING),
a coin whose snapshot stops before the newest complete day (STALE_SYMBOL) and every day skipped between two
recorded bars of a coin (MISSING_BAR) are logged once each; every ingest also lists the missing and stale coins
it saw. The universe stays fixed and the valuation policy unchanged (a coin without a bar keeps its last recorded
close); each run records, per arm and day, the holdings valued at such a stale price, every missing coin-day of
the evaluation window and every baseline allocation that could not be bought (its share stays in cash).
``update`` recomputes every arm from the pinned warm-up and the ledger, from the first decision
bar to the last complete day, under the same costs, limits, capital and days; a run is keyed by the ledger head,
so repeating it changes nothing, and a result for a day an earlier run already reported must be identical
(otherwise the run stops with RETROSPECTIVE_CHANGE). Every update re-reads the registry and refuses unless each
arm still holds a permit for its registered experiment, and unless every pinned file hash is unchanged (a changed
strategy version is never pooled with the old one: it needs a new study).

**Objectives.** A: non-overlapping 14-day windows of net liquidation value (positions valued at the close less
their estimated closing fee and slippage), external cash flows excluded. B: non-overlapping weeks, net return
relative to principal, with P(week >= 20%) and P(week >= 30%) estimated separately. Gross P&L, fees, slippage,
estimated closing costs, realised and unrealised P&L, exposure, drawdowns and external flows (none in a paper
book; deposits and withdrawals are never profit) are recorded apart. A pass or fail claim is made only under a
definition and confidence procedure the owner approved in the decisions file, only at the declared decision
point and only with the declared minimum sample; otherwise it reads NOT AUTHORISED, INTERIM or INSUFFICIENT
EVIDENCE, and every underlying measurement is still recorded. Multiple testing is enforced, not just recorded:
each objective declares a machine-readable claim family ``{"method": "bonferroni", "family": [arm ids]}`` naming
the exact study arms a claim may be made for (baselines are comparators and never belong to one). Every claim of
that objective is made at the effective level 1 - (1 - level) / k derived from the k arms named; an arm outside the
family reads WITHHELD, and an unsupported, incomplete or inconsistent rule withholds every claim of the objective.
A and B each carry their own family and never affect each other.

**Finalising.** ``finalise`` records outcomes only from the latest run, and only if it is ok, reaches the horizon
end, is keyed to the current ledger, matches every recorded hash and reproduces byte for byte from the ledger.
The outcomes are built from exactly the bytes so verified, every check happens before the first registry write,
and a repeat after a partial finalisation completes it only if what is already recorded matches exactly.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
for _p in (APP, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.research_engine.jobs import (GENESIS, OutputExists, canonical, digest_line, held_lock, iso,  # noqa: E402
                                       parse_iso, sha256_bytes, utcnow, write_once_bytes)
import experiment_registry as XR  # noqa: E402

SCHEMA = "of2.forward_enrol.v1"
STUDY_VERSION = "I8-lite.v1"
DEFAULT_STATE = os.path.join(APP, "state", "forward_i8", STUDY_VERSION)
DEFAULT_SHADOW = os.path.join(APP, "state", "shadow")
FROZEN_FILE = os.path.join(APP, "research", "shadow", "FROZEN.json")
LABEL = ("RESEARCH ONLY. Paper-only forward tracking on public market data. Not approved for trading: no orders, "
         "no keys, no capital. Live trading stays locked. Nothing here promotes a strategy.")
FORTNIGHT, WEEK = 14, 7
DEFAULT_HORIZON_DAYS = 364                  # 26 fortnights, 52 weeks: a PROPOSED default the owner approves or sets
WARMUP_MARGIN = 30                          # bars beyond the longest look-back, so exponential averages settle
STALE_DAYS = 2                              # a coin without a bar for longer no longer limits the evaluation date
NOT_AUTHORISED, INSUFFICIENT, INTERIM, WITHHELD = "NOT AUTHORISED", "INSUFFICIENT EVIDENCE", "INTERIM", "WITHHELD"
EXIT_OK, EXIT_PROBLEMS, EXIT_REFUSED = 0, 2, 15
ARM_KINDS = ("specialist", "frozen", "ensemble", "baseline")
SPECIALIST_FAMILIES = ("breakout", "ma_cross", "momentum", "rsi_dip", "relstrength", "rs_breadth", "regime_switch",
                       "rs_exits", "regime_exits")
UNSUPPORTED_FAMILIES = {
    "gbm": "trains on years of history that the forward data source does not hold",
    "trend_combo": "fits on a 1-4 year window of history that the forward data source does not hold",
    "range_4h": "is decided on 4-hour bars; the forward data source holds daily bars only",
}
UNSUPPORTED_UNIVERSES = {
    "top_50": "the point-in-time top 50 is re-ranked every quarter from the volume of every Binance USDT pair; the "
              "authorised forward data source (the frozen shadow tracker) holds only the 25 fixed coins",
}
# Every file whose behaviour the study's results depend on (CRLF-normalised SHA-256, the forward_shadow scheme).
IMPLEMENTATION = sorted({
    "research/forward_enrol.py", "research/auto_explore.py", "research/experiment_registry.py",
    "research/forward_shadow.py", "research/round1.py", "research/portfolio.py", "research/shadow/FROZEN.json",
    "core/research_engine/jobs.py", "core/backtester.py", "core/core_signals.py", "core/indicators.py",
    "core/positions.py", "core/risk_manager.py", "core/validation.py", "core/regime.py", "core/history.py",
    "utils/config.py", "config/config.yaml"})
OWNER_TARGET_A = 0.80                       # the owner's stated target lower bound for Objective A
OWNER_LEVELS_B = (0.20, 0.30)               # the owner's stated weekly return levels for Objective B
A_FIELDS = ("outcome_threshold_usdt", "halt_window_rule", "no_trade_window_rule", "operating_costs_usdt_per_window",
            "confidence_procedure", "confidence_level", "min_windows", "multiplicity", "decision_point")
B_FIELDS = ("principal_definition", "principal_usdt", "acceptance_rule", "confidence_procedure", "confidence_level",
            "min_weeks", "multiplicity", "decision_point")
WINDOW_RULES = ("counts_as_failure", "excluded", "as_measured")
CONFIDENCE_PROCEDURES = ("clopper_pearson_one_sided",)
MULTIPLICITY_METHODS = ("bonferroni",)
CLAIM_KINDS = ("specialist", "frozen", "ensemble")     # baselines are comparators: never in a claim family
FAILED_GATE_LABEL = "FAILED-GATE / EXPERIMENTAL"


class I8Error(RuntimeError):
    """A refusal: the reason is in the message and nothing was written."""


# ---------------------------------------------------------------------------------------------- small helpers
def _modules():
    """The reused engines, imported on first use (each is used unchanged)."""
    import auto_explore as AE
    import forward_shadow as FS
    import portfolio as PF
    import round1 as R1
    return AE, FS, PF, R1


def file_hash(rel: str) -> str:
    with open(os.path.join(APP, *rel.split("/")), "rb") as f:
        return sha256_bytes(f.read().replace(b"\r\n", b"\n"))


def implementation_hashes() -> Dict[str, str]:
    return {rel: file_hash(rel) for rel in IMPLEMENTATION}


def json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _write_once_json(path: str, obj: Any) -> None:
    data = json_bytes(obj)
    try:
        write_once_bytes(path, data)
    except OutputExists:
        with open(path, "rb") as f:
            if f.read() != data:
                raise I8Error(f"{path} exists with other content; pinned files are never rewritten")


def _read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _sha_file(path: str) -> str:
    with open(path, "rb") as f:
        return sha256_bytes(f.read())


def manifest_sha(manifest: Dict[str, Any]) -> str:
    """The registry's content address of a manifest."""
    return sha256_bytes((canonical(manifest) + "\n").encode("utf-8"))


def day_of(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def utc_day(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def next_midnight_after(t: datetime) -> datetime:
    d = t.astimezone(timezone.utc).date()
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc) + timedelta(days=1)


def _portable(path: str) -> str:
    return XR.portable(path)


def same_dir(a: str, b: str) -> bool:
    """Whether two paths name the same folder once resolved ('..', links, and letter case on Windows)."""
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def _check_state_dir(state_dir: str) -> str:
    root = os.path.abspath(state_dir)
    if (root == APP or root.startswith(APP + os.sep)) and not root.startswith(os.path.join(APP, "state") + os.sep):
        raise I8Error("the study folder must be under state/ or outside the app folder")
    return root


def _clean(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, pd.Timestamp):
        return day_of(x)
    return x


# ---------------------------------------------------------------------------------------------- statistics
def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), exact."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def clopper_pearson_lower(k: int, n: int, level: float) -> Optional[float]:
    """One-sided Clopper-Pearson lower bound on a success probability at confidence ``level`` (exact; bisection)."""
    if n <= 0:
        return None
    if k <= 0:
        return 0.0
    alpha, lo, hi = 1.0 - level, 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if binom_sf(k, n, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson_upper(k: int, n: int, level: float) -> Optional[float]:
    if n <= 0:
        return None
    if k >= n:
        return 1.0
    return 1.0 - clopper_pearson_lower(n - k, n, level)


# ---------------------------------------------------------------------------------------------- shadow snapshots
def run_time(run_id: str) -> datetime:
    try:
        return datetime.strptime(run_id, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        raise I8Error(f"{run_id!r} is not a shadow run id (YYYYMMDDTHHMMSSZ)") from None


def latest_shadow_run(shadow_dir: str) -> str:
    runs = os.path.join(shadow_dir, "runs")
    for rid in sorted(os.listdir(runs), reverse=True) if os.path.isdir(runs) else []:
        p = os.path.join(runs, rid, "run.json")
        try:
            run_time(rid)
            if os.path.exists(p) and _read_json(p).get("status") == "ok":
                return rid
        except (I8Error, ValueError, OSError):
            continue
    raise I8Error(f"no shadow run with status ok under {runs}")


_TS_SUFFIXES = (" 00:00:00+00:00", "T00:00:00Z", "T00:00:00+00:00")


def parse_snapshot_csv(data: bytes, name: str) -> List[Tuple[str, float, float, float, float, float]]:
    text = data.decode("utf-8")
    lines = [x.rstrip("\r") for x in text.split("\n") if x.strip()]
    if not lines or not lines[0].startswith("timestamp,created_at,Open,High,Low,Close,Volume"):
        raise I8Error(f"{name}: not a shadow snapshot file (unexpected header)")
    rows, prev = [], ""
    for line in lines[1:]:
        p = line.split(",")
        ts = p[0]
        if len(p) < 7 or len(ts) < 10 or ts[10:] not in _TS_SUFFIXES:
            raise I8Error(f"{name}: malformed daily bar {line[:40]!r}")
        day = ts[:10]
        if day <= prev:
            raise I8Error(f"{name}: bars are not in strictly increasing day order at {day}")
        prev = day
        try:
            o, h, lo, c, v = (float(x) for x in p[2:7])
        except ValueError:
            raise I8Error(f"{name}: non-numeric bar at {day}") from None
        rows.append((day, o, h, lo, c, v))
    return rows


def bar_problem(o: float, h: float, lo: float, c: float, v: float) -> Optional[str]:
    if not all(map(math.isfinite, (o, h, lo, c, v))):
        return "non-finite value"
    if min(o, h, lo, c) <= 0 or v < 0:
        return "non-positive price or negative volume"
    if h < max(o, c) or lo > min(o, c):
        return "high/low inconsistent with open/close"
    return None


def read_snapshot(shadow_dir: str, run_id: str, symbols: List[str]):
    """(rows by symbol, run record, unavailable symbols). Refuses unless the run is ok and every file matches the
    SHA-256 the run recorded for it: nothing is ever read from a partial or altered snapshot."""
    rdir = os.path.join(shadow_dir, "runs", run_id)
    rec_path = os.path.join(rdir, "run.json")
    if not os.path.exists(rec_path):
        raise I8Error(f"shadow run {run_id}: run.json missing")
    rec = _read_json(rec_path)
    if rec.get("status") != "ok" or rec.get("problems"):
        raise I8Error(f"shadow run {run_id}: status {rec.get('status')!r}, problems {rec.get('problems')}")
    rows, unavailable = {}, []
    for s in symbols:
        st = rec.get("data_status", {}).get(s)
        if not isinstance(st, dict):
            unavailable.append(s)
            continue
        p = os.path.join(rdir, "data", f"{s}_1d.csv")
        if not os.path.exists(p):
            raise I8Error(f"shadow run {run_id}: {s} is recorded as available but its file is missing")
        with open(p, "rb") as f:
            data = f.read()
        if sha256_bytes(data) != st.get("sha256"):
            raise I8Error(f"shadow run {run_id}: {s}_1d.csv does not match the SHA-256 the run recorded (altered)")
        rows[s] = parse_snapshot_csv(data, f"{run_id}/{s}_1d.csv")
    return rows, rec, unavailable


# ---------------------------------------------------------------------------------------------- arms
def frozen_spec() -> Dict[str, Any]:
    return _read_json(FROZEN_FILE)


def account_spec(fz: Dict[str, Any]) -> Dict[str, Any]:
    rk, co = fz["risk_conservative"], fz["costs"]
    return {"capital_usdt": float(rk["portfolio_capital_usdt"]),
            "costs": {k: co[k] for k in ("fee_per_side", "slippage", "stop_slippage", "volume_cap_of_prev_bar",
                                         "max_cost_to_risk")},
            "risk": {k: rk[k] for k in ("risk_per_trade", "max_position_pct", "max_exposure_pct",
                                        "max_open_positions", "max_daily_loss_pct", "max_drawdown_pct")},
            "drawdown_halt": "permanent (as configured in the frozen book)", "stop_atr": 3.0,
            "source": "research/shadow/FROZEN.json: the frozen Conservative book of T50/RS3, used by every arm",
            "external_cash_flows": "none: a paper account; deposits and withdrawals would never count as profit"}


def bars_needed(family: str, p: Dict[str, Any]) -> int:
    """The longest look-back of an arm, in daily bars (before WARMUP_MARGIN)."""
    def lb(k):
        return int(p.get(k, 0)) + 1
    n = 15                                                    # ATR(14)
    if family == "breakout":
        n = max(n, lb("entry_n"), lb("exit_n"))
    elif family == "ma_cross":
        n = max(n, lb("slow"))
    elif family == "momentum":
        n = max(n, lb("lookback"))
    elif family == "rsi_dip":
        n = max(n, 5 * lb("n"), 201 if p.get("trend") else 0)
    elif family in ("relstrength", "rs_exits"):
        n = max(n, lb("lookback"))
    elif family == "rs_breadth":
        n = max(n, lb("lookback"), lb("ma_n"))
    elif family in ("regime_switch", "regime_exits"):
        n = max(n, lb("lookback"), 101, 5 * lb("dip_n"))
    elif family == "frozen_T50":
        n = max(n, 51)
    elif family == "frozen_RS3":
        n = max(n, 101)
    if p.get("btc"):
        n = max(n, 101)
    return n


def _gate_record(source_path: Optional[str], trial_id: str) -> Dict[str, Any]:
    """What the legacy register's latest report says about a trial's gates (read-only)."""
    if not source_path:
        return {"available": False}
    rp = os.path.join(os.path.dirname(XR.resolve(source_path)), "reports", "LATEST.json")
    if not os.path.exists(rp):
        return {"available": False}
    raw = open(rp, "rb").read()
    doc = json.loads(raw)
    row = next((r for r in doc.get("table", []) if r.get("trial_id") == trial_id), None)
    if row is None:
        return {"available": False, "report": _portable(rp)}
    return {"available": True, "report": _portable(rp), "report_sha256": sha256_bytes(raw), "cycle": doc.get("cycle"),
            "gates_in_force": doc.get("gates_in_force"), "trials_in_register": doc.get("trials_total"),
            "dev_deflated_sharpe": row.get("dsr"), "passed_dev_gate": bool(row.get("gate_dev")),
            "passed_val_gate": bool(row.get("gate_val")), "passed_holdout_gate": bool(row.get("gate_holdout")),
            "survivor": bool(row.get("survivor"))}


def specialist_record(view: XR.View, key: str) -> Dict[str, Any]:
    """The registry record behind a specialist arm: 'SOURCE:TRIAL' (legacy) or 'XR-nnnnnn' (native)."""
    if ":" in key:
        source, trial = key.split(":", 1)
        exp_id = view.legacy_trials.get((source, trial))
        if exp_id is None:
            raise I8Error(f"{key}: no such trial in the unified registry (run sync-legacy first?)")
    else:
        exp_id, source, trial = key, None, None
    e = view.experiments.get(exp_id)
    if e is None:
        raise I8Error(f"{key}: {exp_id} is not a registered experiment")
    m = view.manifests[e["manifest_sha"]]
    out = view.outcomes.get(exp_id)
    if out is None or out["status"] != "completed":
        raise I8Error(f"{key}: {exp_id} has no completed outcome; only a completed experiment can be enrolled")
    fam = m["family"]
    if fam in UNSUPPORTED_FAMILIES:
        raise I8Error(f"{key}: family {fam} {UNSUPPORTED_FAMILIES[fam]}")
    if fam not in SPECIALIST_FAMILIES:
        raise I8Error(f"{key}: family {fam} is not an auto_explore family this study can run")
    if m["universe"] in UNSUPPORTED_UNIVERSES:
        raise I8Error(f"{key}: universe {m['universe']}: {UNSUPPORTED_UNIVERSES[m['universe']]}")
    if m["universe"] != "25_coins":
        raise I8Error(f"{key}: universe {m['universe']!r} is not the 25-coin universe the forward source holds")
    rec = {"registry_exp_id": exp_id, "legacy_source": source, "legacy_trial_id": trial, "family": fam,
           "params": m["params"], "candidate_key": e["candidate_key"], "evidence_class": e["evidence_class"],
           "data_role": e["data_role"], "data_window": m["data_window"], "protocol_id": e["protocol_id"],
           "outcome": out["status"], "manifest_sha": e["manifest_sha"]}
    rec["gates"] = _gate_record(view.sources.get(source), trial) if source else {"available": False}
    rec["eligible_under_protocol_gates"] = bool(rec["gates"].get("survivor"))
    # a trial that passed no gate (or whose gate record is unavailable) stays FAILED-GATE / EXPERIMENTAL: enrolment
    # in a forward study tests it; it approves nothing
    rec["evidence_label"] = ("ELIGIBLE UNDER THE PROTOCOL GATES (forward test pending; not approved for trading)"
                             if rec["eligible_under_protocol_gates"] else FAILED_GATE_LABEL)
    return rec


def _arm(arm_id, kind, family, params, **kw) -> Dict[str, Any]:
    a = {"arm_id": arm_id, "kind": kind, "family": family, "params": params,
         "candidate_key": XR.candidate_key(family, params)}
    a.update(kw)
    return a


def build_arms(view: Optional[XR.View], fz: Dict[str, Any], available: List[str], specialists: List[str],
               ensemble: Optional[List[str]], include_frozen: bool = True) -> List[Dict[str, Any]]:
    main = [s for s in fz["strategies"]["RS3"]["universe"] if s in available]
    t50 = [s for s in fz["strategies"]["T50"]["universe"] if s in available]
    arms: List[Dict[str, Any]] = []
    for key in specialists:
        if view is None:
            raise I8Error("specialist arms need the unified registry")
        rec = specialist_record(view, key)
        aid = f"SP-{rec['legacy_trial_id'] or rec['registry_exp_id']}"
        if any(a["arm_id"] == aid for a in arms):
            raise I8Error(f"{key}: arm {aid} is listed twice")
        arms.append(_arm(aid, "specialist", rec["family"], rec["params"], record=rec,
                         universe={"name": "25_coins", "signal_coins": t50, "book_coins": main,
                                   "rule": "signals over the 25 frozen coins with data at the lock (the panel the "
                                           "exploration ranked over); trades only the main coins, as scored"},
                         engine="auto_explore.Evaluator.signals + auto_explore.simulate_fast (halt as configured)",
                         warmup_bars_needed=bars_needed(rec["family"], rec["params"])))
    if include_frozen:
        for name, coins in (("T50", t50), ("RS3", main)):
            params = {"strategy": name, "frozen_fingerprint": fz["fingerprints"][name]}
            arms.append(_arm(name, "frozen", f"frozen_{name}", params, record={
                "frozen_file": "research/shadow/FROZEN.json", "frozen_at_utc": fz.get("frozen_at_utc"),
                "fingerprint": fz["fingerprints"][name], "rules": fz["strategies"][name]},
                universe={"name": f"{name} frozen universe", "coins": coins},
                engine="round1.signals + forward_shadow.portfolio_book (frozen, unchanged)",
                warmup_bars_needed=bars_needed(f"frozen_{name}", {})))
    ids = [a["arm_id"] for a in arms]
    members = list(ensemble) if ensemble is not None else list(ids)
    if members:
        bad = [m for m in members if m not in ids]
        if bad or len(set(members)) != len(members) or len(members) < 2:
            raise I8Error(f"ensemble members must be two or more distinct strategy arms of this study (bad: {bad})")
        arms.append(_arm("ENS_EQ", "ensemble", "static_equal_risk",
                         {"members": members, "weighting": "equal_capital_sleeves", "rebalance": "never"},
                         rule="each member runs its own unchanged book with the same limits on 1/N of the capital; "
                              "each book risks 0.5% of its own equity per trade, so each member has the same risk "
                              "budget; a halted sleeve stays in cash; no weight ever changes",
                         warmup_bars_needed=max(next(a for a in arms if a["arm_id"] == m)["warmup_bars_needed"]
                                                for m in members)))
    arms.append(_arm("CASH", "baseline", "baseline_cash", {}, rule="no trades", warmup_bars_needed=1))
    arms.append(_arm("BTC_HOLD", "baseline", "baseline_hold", {"coins": ["BTCUSDT"], "exposure": 0.30},
                     rule="buy BTC for 30% of the capital (the gross exposure cap) at the first open, hold",
                     warmup_bars_needed=1))
    arms.append(_arm("EW_HOLD", "baseline", "baseline_hold", {"coins": main, "exposure": 0.30},
                     rule="buy the main coins in equal shares for 30% of the capital in all at the first open, hold",
                     warmup_bars_needed=1))
    return arms


def arm_fingerprint(arm: Dict[str, Any], account: Dict[str, Any], impl: Dict[str, str]) -> str:
    core = {k: arm[k] for k in ("arm_id", "kind", "family", "params", "candidate_key", "universe", "engine")
            if k in arm}
    return sha256_bytes(canonical({"arm": core, "account": account, "implementation_sha256": impl}).encode())


# ---------------------------------------------------------------------------------------------- claim families
def claim_family(multiplicity: Any, arms: Optional[List[Dict[str, Any]]]) -> Tuple[Optional[Dict[str, Any]],
                                                                                    List[str]]:
    """The preregistered claim family of one objective, checked against the study's arms: (family, problems).

    ``multiplicity`` must be exactly {"method": "bonferroni", "family": [arm ids]}: the arm ids a claim may be made
    for, each a strategy arm of the study (never a baseline), each named once. Free text, another method, an
    unknown or duplicated arm, or a missing arm list is a problem, and any problem withholds every claim of the
    objective."""
    if not isinstance(multiplicity, dict):
        return None, ['multiplicity must be {"method": "bonferroni", "family": [arm ids]}: free text cannot be '
                      "enforced"]
    problems = []
    extra = sorted(set(multiplicity) - {"method", "family"})
    if extra:
        problems.append(f"unknown multiplicity fields {extra}")
    if multiplicity.get("method") not in MULTIPLICITY_METHODS:
        problems.append(f"unsupported multiplicity method {multiplicity.get('method')!r} (supported: "
                        f"{', '.join(MULTIPLICITY_METHODS)})")
    fam = multiplicity.get("family")
    if not isinstance(fam, list) or not fam or not all(isinstance(x, str) and x for x in fam):
        problems.append("the claim family must be a non-empty list of arm ids")
    elif len(set(fam)) != len(fam):
        problems.append("the claim family names an arm more than once")
    elif arms is None:
        problems.append("the claim family cannot be checked without the study's arm list")
    else:
        kinds = {a["arm_id"]: a["kind"] for a in arms}
        unknown = [x for x in fam if x not in kinds]
        comparators = [x for x in fam if x in kinds and kinds[x] not in CLAIM_KINDS]
        if unknown:
            problems.append(f"the claim family names arms that are not in the study: {unknown}")
        if comparators:
            problems.append(f"baselines are comparators and cannot be in a claim family: {comparators}")
    if problems:
        return None, problems
    return {"method": multiplicity["method"], "arms": list(fam)}, []


def effective_confidence(level: Any, family: Dict[str, Any]) -> float:
    """Bonferroni over the k arms of the family: each claim is made at 1 - (1 - level) / k, so the chance that any
    of the k lower bounds is wrong is at most 1 - level."""
    if not family or family.get("method") != "bonferroni" or not family.get("arms"):
        raise I8Error("no valid claim family")
    return 1.0 - (1.0 - float(level)) / len(family["arms"])


# ---------------------------------------------------------------------------------------------- draft
def objectives_from(decisions: Optional[Dict[str, Any]], arms: Optional[List[Dict[str, Any]]] = None
                    ) -> Dict[str, Any]:
    """The objective definitions: fields the owner has not decided stay null and their claims NOT AUTHORISED. The
    claim family of each objective is checked against ``arms`` (the study's arms); without them no objective can
    be authorised."""
    da = (decisions or {}).get("objective_A") or {}
    db = (decisions or {}).get("objective_B") or {}
    a = {k: da.get(k) for k in A_FIELDS}
    b = {k: db.get(k) for k in B_FIELDS}
    a.update(name="P(net account outcome over 14 calendar days > 0)", owner_target_lower_bound=OWNER_TARGET_A,
             window="non-overlapping 14-day windows from observations_from; net liquidation value at each window's "
                    "first and last daily close; external cash flows excluded")
    b.update(name="net weekly profit relative to principal", owner_levels=list(OWNER_LEVELS_B),
             window="non-overlapping 7-day windows from observations_from; net liquidation value change less "
                    "external cash flows, divided by principal",
             principal_fallback="the paper account's starting capital, labelled as such, until the owner defines "
                                "principal (Capital Controller)")
    a["missing"] = [k for k in A_FIELDS if a[k] in (None, "", [])]
    b["missing"] = [k for k in B_FIELDS if b[k] in (None, "", []) and k != "principal_usdt"]
    for spec, check in ((a, _valid_a), (b, _valid_b)):
        fam, problems = (claim_family(spec["multiplicity"], arms) if spec["multiplicity"] not in (None, "", [])
                         else (None, []))
        spec["claim_family"], spec["claim_family_problems"] = fam, problems
        spec["authorised"] = bool(not spec["missing"] and not problems and _valid(check, spec))
        if not spec["missing"] and not spec["authorised"]:
            spec["missing"] = problems or ["a valid definition (a field has an unknown value)"]
        spec["effective_confidence_level"] = (effective_confidence(spec["confidence_level"], fam)
                                              if spec["authorised"] else None)
    return {"A": a, "B": b, "independent": "A and B are separate objectives, each with its own claim family, and "
                                           "are reported separately"}


def _valid(check, spec) -> bool:
    try:
        return bool(check(spec))
    except (TypeError, ValueError, AttributeError):
        return False


def _valid_a(a: Dict[str, Any]) -> bool:
    return (a["halt_window_rule"] in WINDOW_RULES and a["no_trade_window_rule"] in WINDOW_RULES
            and a["confidence_procedure"] in CONFIDENCE_PROCEDURES and 0.5 < float(a["confidence_level"]) < 1
            and int(a["min_windows"]) >= 1 and a["decision_point"] == "horizon_end"
            and math.isfinite(float(a["outcome_threshold_usdt"]))
            and float(a["operating_costs_usdt_per_window"]) >= 0)


def _valid_b(b: Dict[str, Any]) -> bool:
    r = b["acceptance_rule"]
    return (isinstance(r, dict) and float(r.get("weekly_return_at_least", -1)) in OWNER_LEVELS_B
            and 0 < float(r.get("min_probability_lower_bound", -1)) < 1
            and b["confidence_procedure"] in CONFIDENCE_PROCEDURES and 0.5 < float(b["confidence_level"]) < 1
            and int(b["min_weeks"]) >= 1 and b["decision_point"] == "horizon_end"
            and (b.get("principal_usdt") is None or float(b["principal_usdt"]) > 0))


def build_draft(registry_root: Optional[str], shadow_dir: str, specialists: List[str],
                ensemble: Optional[List[str]] = None, include_frozen: bool = True,
                horizon_days: int = DEFAULT_HORIZON_DAYS, selection_rule: Optional[str] = None,
                title: Optional[str] = None) -> Dict[str, Any]:
    """Everything the study will fix, built read-only from the registry, FROZEN.json and the latest snapshot. The
    lock adds the protocol, the registry clock, observations_from and the warm-up pin."""
    _, FS, _, _ = _modules()
    fz, frozen_problems = FS.load_frozen()
    if frozen_problems:
        raise I8Error(f"the frozen implementation changed ({frozen_problems}); T50/RS3 cannot be enrolled")
    symbols = sorted(set(fz["strategies"]["T50"]["universe"]) | set(fz["strategies"]["RS3"]["universe"]))
    rid = latest_shadow_run(shadow_dir)
    rows, rec, unavailable = read_snapshot(shadow_dir, rid, symbols)
    last = {s: r[-1][0] for s, r in rows.items() if r}
    newest = max(last.values())
    fresh = sorted(s for s, d in last.items() if utc_day(d) >= utc_day(newest) - pd.Timedelta(days=STALE_DAYS))
    view = XR.Registry(registry_root).view() if registry_root else None
    arms = build_arms(view, fz, fresh, specialists, ensemble, include_frozen)
    impl = implementation_hashes()
    account = account_spec(fz)
    bars = {s: len(r) for s, r in rows.items()}
    for a in arms:
        coins = a.get("universe", {}).get("signal_coins") or a.get("universe", {}).get("coins") or ["BTCUSDT"]
        have = min(bars.get(s, 0) for s in coins if s in fresh) if any(s in fresh for s in coins) else 0
        a["warmup_bars_at_draft"] = have
        a["warmup_adequate"] = have >= a["warmup_bars_needed"] + WARMUP_MARGIN
        a["fingerprint"] = arm_fingerprint(a, account, impl)
    short = [a["arm_id"] for a in arms if not a["warmup_adequate"]]
    if short:
        raise I8Error(f"not enough warm-up history for {short} (need look-back + {WARMUP_MARGIN} bars)")
    spec_rule = selection_rule or ("specialists: exactly the listed registry records (owner-approved list); none "
                                   "is selected by this module")
    return {
        "schema": SCHEMA, "kind": "forward_study_draft", "study_version": STUDY_VERSION, "label": LABEL,
        "title": title or "I8-lite forward study v1: existing strategies, a static equal-risk ensemble and baselines",
        "arms": arms, "account": account, "implementation_sha256": impl,
        "account_simulators": {"frozen": "research/portfolio.py::simulate via forward_shadow.portfolio_book",
                               "specialist": "auto_explore.simulate_fast (bit-identical to the frozen book; adds "
                                             "the exit-family trailing stop and target only for those families)",
                               "baseline": "research/forward_enrol.py (buy at the first open with fee and slippage, "
                                           "hold, mark at each close)",
                               "ensemble": "sum of the members' books, each on 1/N of the capital"},
        "selection_rule": {"specialists": spec_rule,
                           "frozen": "T50 and RS3 as existing comparison arms (frozen 2026-11; FROZEN.json)",
                           "baselines": "cash, BTC buy-and-hold, equal-weight buy-and-hold of the main coins",
                           "ensemble": "one static equal-risk ensemble of the listed members; no learned ensemble"},
        "data": {"source": "frozen shadow tracker daily snapshots (state/shadow/runs/<run>/data/<SYMBOL>_1d.csv)",
                 "producer": "research/forward_shadow.py update (scheduled task \\OnlyFunds\\OF2 Shadow Daily "
                             "Update); its own source: " + fz["data_source"],
                 "verification": "run status ok and no frozen problems; every file's SHA-256 equals the run's "
                                 "data_status record; complete bars only (closed before the run started)",
                 "interval": "1d (UTC days)", "symbols": symbols, "available_at_draft": fresh,
                 "unavailable_at_draft": sorted(set(symbols) - set(fresh)),
                 "universe_rule": "the coins with fresh data at the lock form the study's fixed universe; a coin "
                                  "that goes stale keeps its last price; a coin that appears later is ignored",
                 "network": "none in this module", "draft_snapshot_run": rid,
                 "source_dir": os.path.abspath(shadow_dir),
                 "source_rule": "the study reads snapshots only from this folder: the lock refuses another folder, "
                                "the lock intent pins it with the warm-up, and ingestion refuses any folder that "
                                "does not resolve to it"},
        "time_rules": {
            "lock": "the registry clock when the study is registered",
            "observations_from": "the first 00:00 UTC strictly after the lock",
            "forward_bar": "a daily bar (open time D) closes at D + 1 day and is a forward observation only if it "
                           "closes after the lock",
            "first_decision": "at the close of the bar that closes at observations_from",
            "first_fill": "at the open of the next daily bar",
            "warm_up": "bars closing at or before the lock, pinned once at the lock from the latest snapshot (which "
                       "must hold the bar of the day before the first decision bar), are read only to compute "
                       "indicators; no decision, fill, P&L or statistic is dated before the first decision bar",
            "complete_bar": "a bar is accepted only if it closed at or before the snapshot run's start time",
            "existing_forward_shadows": "keep their own history and rules; nothing of theirs is imported",
            "excluded_windows": "explored 2019-2024 and consumed 2025 to the lock are never observations here; P4's "
                                "2027 cutoffs belong to the P4 study only",
            "horizon_days": int(horizon_days)},
        "evidence_rules": {"ledger": "append-only, hash-chained; each (symbol, day) once; day order per coin",
                           "revision": "a differing later copy of a recorded bar is logged (REVISION); the first "
                                       "record is kept", "late_bar": "a bar older than its coin's last recorded "
                                                                     "bar is refused (LATE_BAR)",
                           "recompute": "every update recomputes every arm from the pinned warm-up and the ledger; a "
                                        "day already reported must reproduce exactly (else RETROSPECTIVE_CHANGE)",
                           "version_pooling": "a changed file hash stops the study; a new strategy version needs a "
                                              "new study", "permits": "every update needs a registry permit for "
                                                                      "each arm's registered experiment"},
        "comparisons": {"arms_compared_under": "the same ledger, days, information, costs, limits and capital",
                        "baselines": ["CASH", "BTC_HOLD", "EW_HOLD"],
                        "claims": "descriptive differences only, unless the owner approves a comparison procedure"},
        "reporting": {
            "net_liquidation_value": "cash + positions at the close less their estimated closing fee and slippage",
            "gross_pnl": "net P&L (mark to market) + fees + slippage paid",
            "fees": "entry and exit fees paid", "execution_costs": "entry, exit and stop slippage paid",
            "estimated_closing_costs": "fee and slippage to close the open positions at the last close",
            "realised_pnl": "net P&L of closed positions", "unrealised_pnl": "open positions at the close, net of "
                                                                             "their entry costs, before closing costs",
            "exposure": "position value / equity at each close", "drawdown": "from the running peak, mark to market "
                                                                             "and net liquidation value",
            "external_cash_flows": "recorded apart and never counted as profit (none in a paper account)"},
        "evaluation_schedule": {"update": "after each daily shadow run, by the manual 'run' command (no scheduled "
                                          "task is added)",
                                "interim": "weekly and fortnightly windows are reported as they complete; interim "
                                           "results never change the rules",
                                "decision_point": "the horizon end, only for objectives the owner authorised",
                                "final": "'finalise' records each arm's outcome in the registry after the horizon"},
        "objectives": objectives_from(None, arms),
        "claim_family_rule": {"format": {"method": "bonferroni", "family": ["<strategy arm id>", "..."]},
                              "eligible_arms": [a["arm_id"] for a in arms if a["kind"] in CLAIM_KINDS],
                              "meaning": "each objective names the exact arms it may make claims for; every claim "
                                         "is made at 1 - (1 - level) / k for the k arms named; other arms read "
                                         "WITHHELD; baselines are comparators and never in a family"},
        "protocol_draft": {"name": f"forward:{STUDY_VERSION}",
                           "statistical_procedure": "none authorised yet: measurements only until the owner "
                                                    "approves a confidence procedure in the decisions file",
                           "multiplicity": "none authorised yet (the arms are listed; no claim is made)",
                           "effective_trials_method": None, "validation_windows": []},
        "decisions_required": decisions_required(),
    }


def decisions_required() -> List[Dict[str, str]]:
    return [
        {"id": "D1", "decision": "approve the exact arm list (specialists, T50/RS3, ensemble members, baselines) and "
                                 "this draft's SHA-256", "needed_for": "the lock"},
        {"id": "D2", "decision": "approve the protocol (approved_by, approval_ref)", "needed_for": "the lock"},
        {"id": "D3", "decision": "horizon_days (default 364 = 26 fortnights)", "needed_for": "the lock"},
        {"id": "D4", "decision": "Objective A: outcome threshold, halt and no-trade window rules, operating costs, "
                                 "confidence procedure and level, minimum windows, and its claim family "
                                 '{"method": "bonferroni", "family": [strategy arm ids]}',
         "needed_for": "any Objective A claim (measurements are kept regardless)"},
        {"id": "D5", "decision": "Objective B: principal definition, acceptance rule, confidence procedure and level, "
                                 'minimum weeks, and its own claim family {"method": "bonferroni", "family": [...]}',
         "needed_for": "any Objective B claim"},
        {"id": "D6", "decision": "passive baselines at the 30% gross exposure cap (proposed) or fully invested",
         "needed_for": "the lock"},
    ]


# ---------------------------------------------------------------------------------------------- the store
class Store:
    def __init__(self, state_dir: Optional[str] = None):
        self.root = _check_state_dir(state_dir or DEFAULT_STATE)
        self.study_path = os.path.join(self.root, "study.json")
        self.intent_path = os.path.join(self.root, "lock_intent.json")
        self.warmup_path = os.path.join(self.root, "warmup.json")
        self.ledger_path = os.path.join(self.root, "ledger.jsonl")
        self.runs_path = os.path.join(self.root, "runs.jsonl")
        self.lock_path = os.path.join(self.root, "store.lock")

    def locked(self):
        os.makedirs(self.root, exist_ok=True)
        return held_lock(self.lock_path, 30.0)

    def study(self) -> Dict[str, Any]:
        if not os.path.exists(self.study_path):
            raise I8Error(f"no locked study in {self.root} (run 'lock' first)")
        return _read_json(self.study_path)


def read_chain(path: str) -> Tuple[List[Dict[str, Any]], str, List[str]]:
    """(entries, head, problems) of a hash-chained JSON-lines file. A torn final line is a problem (see recover)."""
    if not os.path.exists(path):
        return [], GENESIS, []
    with open(path, "rb") as f:
        raw = f.read()
    problems: List[str] = []
    if raw and not raw.endswith(b"\n"):
        problems.append(f"{os.path.basename(path)}: the final record is incomplete (interrupted write); run 'recover'")
        raw = raw[:raw.rfind(b"\n") + 1]
    entries, prev = [], GENESIS
    for i, line in enumerate(raw.decode("utf-8").split("\n")[:-1] if raw else [], 1):
        try:
            e = json.loads(line)
        except ValueError:
            problems.append(f"{os.path.basename(path)} line {i}: not valid JSON")
            break
        if not isinstance(e, dict) or e.get("prev_sha256") != prev or e.get("seq") != i or canonical(e) != line:
            problems.append(f"{os.path.basename(path)} line {i}: chain broken (edited, reordered or deleted)")
            break
        prev = digest_line(line)
        entries.append(e)
    return entries, prev, problems


def append_chain(path: str, items: List[Dict[str, Any]], entries: List[Dict[str, Any]], head: str,
                 stamp: str) -> Tuple[List[Dict[str, Any]], str]:
    buf, prev, seq, out = [], head, len(entries), []
    for item in items:
        seq += 1
        e = {**item, "seq": seq, "prev_sha256": prev, "recorded_utc": stamp}
        line = canonical(e)
        buf.append(line + "\n")
        prev = digest_line(line)
        out.append(e)
    if buf:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "ab") as f:
            f.write("".join(buf).encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
    return entries + out, prev


def recover(state_dir: Optional[str] = None, now_fn=utcnow) -> Dict[str, Any]:
    """Quarantine an incomplete final record of the ledger or the run index (an interrupted write). Safe to repeat."""
    store = Store(state_dir)
    done = {}
    with store.locked():
        for path in (store.ledger_path, store.runs_path):
            if not os.path.exists(path):
                continue
            with open(path, "rb") as f:
                raw = f.read()
            if not raw or raw.endswith(b"\n"):
                continue
            cut = raw.rfind(b"\n") + 1
            torn = raw[cut:]
            q = os.path.join(store.root, "quarantine", f"torn-{os.path.basename(path)}-{sha256_bytes(torn)}.bin")
            try:
                write_once_bytes(q, torn)
            except OutputExists:
                pass
            with open(path, "r+b") as f:
                f.truncate(cut)
                f.flush()
                os.fsync(f.fileno())
            entries, head, problems = read_chain(path)
            if problems:
                raise I8Error(f"{os.path.basename(path)} is damaged beyond a torn final record: {problems}")
            append_chain(path, [{"kind": "recovery", "quarantined": os.path.relpath(q, store.root),
                                 "bytes": len(torn)}], entries, head, iso(now_fn()))
            done[os.path.basename(path)] = len(torn)
    return {"recovered": done}


# ---------------------------------------------------------------------------------------------- lock
def _protocol_manifest(draft: Dict[str, Any], decisions: Dict[str, Any]) -> Dict[str, Any]:
    obj = objectives_from(decisions, draft["arms"])
    p = draft["protocol_draft"]
    proc = {k: {f: obj[k][f] for f in ("confidence_procedure", "confidence_level", "decision_point")}
            for k in ("A", "B")}
    return {"schema": XR.SCHEMA, "kind": "protocol", "name": p["name"],
            "gates": {"objective_A": {k: v for k, v in obj["A"].items() if k != "missing"},
                      "objective_B": {k: v for k, v in obj["B"].items() if k != "missing"}},
            "statistical_procedure": proc if (obj["A"]["authorised"] or obj["B"]["authorised"])
            else p["statistical_procedure"],
            "multiplicity": {k: {"claim_family": obj[k]["claim_family"],
                                 "effective_confidence_level": obj[k]["effective_confidence_level"]}
                             for k in ("A", "B") if obj[k]["authorised"]}
            if (obj["A"]["authorised"] or obj["B"]["authorised"]) else p["multiplicity"],
            "effective_trials_method": None, "costs": draft["account"]["costs"], "validation_windows": [],
            "approved_by": decisions["approved_by"], "approval_ref": decisions["approval_ref"],
            "study_version": STUDY_VERSION}


def _check_decisions(draft_bytes: bytes, draft: Dict[str, Any], dec: Dict[str, Any]) -> None:
    for k in ("approved_by", "approval_ref"):
        if not str(dec.get(k) or "").strip():
            raise I8Error(f"the decisions file has no {k}: the lock needs the owner's recorded approval")
    if dec.get("approved_draft_sha256") != sha256_bytes(draft_bytes):
        raise I8Error("the decisions file does not approve this exact draft (approved_draft_sha256 differs)")
    if sorted(dec.get("arms_approved") or []) != sorted(a["arm_id"] for a in draft["arms"]):
        raise I8Error("the decisions file's arms_approved is not exactly the draft's arm list")
    if dec.get("baseline_exposure", 0.30) != 0.30:
        raise I8Error("this draft defines the passive baselines at the 30% gross cap; rebuild the draft to change it")


def lock(draft_path: str, decisions_path: str, state_dir: Optional[str] = None,
         registry_root: Optional[str] = None, shadow_dir: Optional[str] = None, now_fn=utcnow) -> Dict[str, Any]:
    """Register the protocol, the study (the lock) and one FORWARD experiment per arm, then pin the warm-up. Every
    step is idempotent, so an interrupted lock resumes; a lock that is already complete is returned unchanged."""
    _, FS, _, _ = _modules()
    with open(draft_path, "rb") as f:
        draft_bytes = f.read()
    draft = json.loads(draft_bytes)
    if draft.get("schema") != SCHEMA or draft.get("kind") != "forward_study_draft":
        raise I8Error("not a forward study draft")
    dec = _read_json(decisions_path)
    _check_decisions(draft_bytes, draft, dec)
    impl = implementation_hashes()
    if impl != draft["implementation_sha256"]:
        changed = sorted(k for k in impl if impl[k] != draft["implementation_sha256"].get(k))
        raise I8Error(f"implementing files changed since the draft ({changed}); rebuild the draft")
    if FS.load_frozen()[1]:
        raise I8Error("the frozen implementation changed; T50/RS3 cannot be enrolled")
    store = Store(state_dir)
    shadow_dir = shadow_dir or DEFAULT_SHADOW
    src = draft["data"].get("source_dir")
    if not src:
        raise I8Error("the draft does not name its snapshot folder; rebuild the draft")
    if not same_dir(shadow_dir, src):
        raise I8Error(f"the draft was built from snapshot folder {src}; a lock cannot read another folder "
                      f"({os.path.abspath(shadow_dir)})")
    reg = XR.Registry(registry_root, now_fn=now_fn)
    with store.locked():
        if os.path.exists(store.study_path):
            return store.study()
        horizon = int(dec.get("horizon_days") or draft["time_rules"]["horizon_days"])
        if os.path.exists(store.intent_path):
            intent = _read_json(store.intent_path)
            if intent["draft_sha256"] != sha256_bytes(draft_bytes):
                raise I8Error("this study folder holds an unfinished lock of another draft")
            # the warm-up was pinned from the folder the intent names: the lock completes only on that folder
            if not intent.get("shadow_dir") or not same_dir(shadow_dir, intent["shadow_dir"]):
                raise I8Error(f"this unfinished lock pinned its warm-up from snapshot folder "
                              f"{intent.get('shadow_dir')}; it cannot be completed with another folder "
                              f"({os.path.abspath(shadow_dir)})")
        else:
            now = now_fn()
            obs = next_midnight_after(now)
            d0 = (obs - timedelta(days=1)).date().isoformat()
            rid = latest_shadow_run(shadow_dir)
            symbols = draft["data"]["symbols"]
            rows, _, _ = read_snapshot(shadow_dir, rid, symbols)
            want_last = (obs - timedelta(days=2)).date().isoformat()          # the day before the first decision bar
            avail = draft["data"]["available_at_draft"]
            stale_now = [s for s in avail if not rows.get(s) or rows[s][-1][0] != want_last]
            if stale_now:
                raise I8Error(f"the latest snapshot ({rid}) does not end on {want_last} for {stale_now}: lock after "
                              "the day's shadow run, so the warm-up is complete up to the first decision bar")
            warm = {s: [list(r) for r in rows[s] if r[0] <= want_last] for s in avail}
            for a in draft["arms"]:
                coins = a.get("universe", {}).get("signal_coins") or a.get("universe", {}).get("coins") or []
                have = min((len(warm[s]) for s in coins if s in warm), default=10 ** 6)
                if have < a["warmup_bars_needed"] + WARMUP_MARGIN:
                    raise I8Error(f"{a['arm_id']}: only {have} warm-up bars at the lock")
            warm_doc = {"schema": SCHEMA, "kind": "warmup_pin", "source_run": rid, "through_day": want_last,
                        "rows": warm, "meaning": "bars closing at or before the lock; indicators only"}
            intent = {"schema": SCHEMA, "kind": "lock_intent", "draft_sha256": sha256_bytes(draft_bytes),
                      "intent_utc": iso(now), "observations_from": iso(obs), "first_decision_day": d0,
                      "horizon_end_day": (utc_day(d0) + pd.Timedelta(days=horizon)).strftime("%Y-%m-%d"),
                      "horizon_days": horizon, "warmup_sha256": sha256_bytes(json_bytes(warm_doc)),
                      "warmup_source_run": rid, "shadow_dir": os.path.abspath(shadow_dir)}
            _write_once_json(store.warmup_path, warm_doc)
            _write_once_json(store.intent_path, intent)
        if parse_iso(intent["observations_from"]) <= now_fn():
            raise I8Error("the unfinished lock's observations_from has passed; use a new study folder")
        if _sha_file(store.warmup_path) != intent["warmup_sha256"]:
            raise I8Error("warmup.json does not match the lock intent")
        pman = _protocol_manifest(draft, dec)
        v = reg.view()
        psha = manifest_sha(pman)
        pid = psha if psha in v.protocols else reg.register_protocol(pman)["protocol_id"]
        obj = objectives_from(dec, draft["arms"])
        smanifest = {
            "schema": XR.SCHEMA, "kind": "study", "evidence_class": XR.FORWARD, "title": draft["title"],
            "candidates": [a["candidate_key"] for a in draft["arms"]],
            "decision_rule": ("objective claims only as authorised in objectives (A/B), at the horizon end"
                              if (obj["A"]["authorised"] or obj["B"]["authorised"]) else
                              "NOT AUTHORISED: measurements only; no pass or fail claim in this study version"),
            "horizon": {"days": intent["horizon_days"], "first_decision_day": intent["first_decision_day"],
                        "horizon_end_day": intent["horizon_end_day"]},
            "confidence_procedure": ({k: obj[k]["confidence_procedure"] for k in ("A", "B")}
                                     if (obj["A"]["authorised"] or obj["B"]["authorised"]) else
                                     "NOT AUTHORISED: none approved; intervals are not computed"),
            "observations_from": intent["observations_from"], "data_source": draft["data"],
            "costs": draft["account"]["costs"], "protocol_id": pid,
            "i8": {"schema": SCHEMA, "study_version": STUDY_VERSION, "draft_sha256": intent["draft_sha256"],
                   "arms": draft["arms"], "account": draft["account"], "objectives": obj,
                   "time_rules": draft["time_rules"], "evidence_rules": draft["evidence_rules"],
                   "selection_rule": draft["selection_rule"], "comparisons": draft["comparisons"],
                   "reporting": draft["reporting"], "evaluation_schedule": draft["evaluation_schedule"],
                   "account_simulators": draft["account_simulators"],
                   "implementation_sha256": draft["implementation_sha256"],
                   "warmup": {"sha256": intent["warmup_sha256"], "source_run": intent["warmup_source_run"]},
                   "shadow_dir": intent["shadow_dir"],
                   "decisions": {k: dec.get(k) for k in ("approved_by", "approval_ref", "approved_draft_sha256",
                                                         "arms_approved", "horizon_days")},
                   "label": LABEL}}
        ssha = manifest_sha(smanifest)
        st = next((s for s in v.studies.values() if s["manifest_sha"] == ssha), None) or reg.register_study(smanifest)
        exp_ids: Dict[str, str] = {}
        obs_day = parse_iso(intent["observations_from"]).date().isoformat()
        for a in sorted(draft["arms"], key=lambda x: x["kind"] == "ensemble"):
            kind = {"specialist": "specialist", "frozen": "comparison", "ensemble": "ensemble",
                    "baseline": "baseline"}[a["kind"]]
            m = {"schema": XR.SCHEMA, "kind": "experiment",
                 "hypothesis": f"forward arm {a['arm_id']} of {STUDY_VERSION}: its paper account under the study's "
                               "rules (measurement; claims only as the study authorises)",
                 "experiment_kind": kind, "family": a["family"], "params": a["params"],
                 "universe": f"i8:{a.get('universe', {}).get('name', a['arm_id'])}",
                 "code_hashes": draft["implementation_sha256"],
                 "data_fingerprints": {"forward_ledger": f"i8-forward-ledger:{STUDY_VERSION}:{st['study_id']}"},
                 "feature_version": f"{SCHEMA}:{STUDY_VERSION}", "data_role": XR.NEW,
                 "data_window": {"from": obs_day, "to": intent["horizon_end_day"]},
                 "selection_rule": canonical(draft["selection_rule"]), "costs": draft["account"]["costs"],
                 "protocol_id": pid, "evidence_class": XR.FORWARD, "arm_id": a["arm_id"],
                 "arm_fingerprint": a["fingerprint"]}
            deps = tuple(exp_ids[mm] for mm in a["params"]["members"]) if a["kind"] == "ensemble" else ()
            exp_ids[a["arm_id"]] = reg.register_experiment(m, study_id=st["study_id"], depends_on=deps)["exp_id"]
        study = {"schema": SCHEMA, "kind": "study", "study_version": STUDY_VERSION, "label": LABEL,
                 "registry_root": reg.root, "study_id": st["study_id"], "study_manifest_sha": ssha,
                 "protocol_id": pid, "lock_utc": st["lock_utc"], "observations_from": st["observations_from"],
                 "first_decision_day": intent["first_decision_day"], "horizon_end_day": intent["horizon_end_day"],
                 "arms": [{"arm_id": a["arm_id"], "exp_id": exp_ids[a["arm_id"]], "candidate_key": a["candidate_key"],
                           "fingerprint": a["fingerprint"]} for a in draft["arms"]],
                 "warmup_sha256": intent["warmup_sha256"], "shadow_dir": intent["shadow_dir"],
                 "implementation_sha256": draft["implementation_sha256"], "manifest": smanifest}
        _write_once_json(store.study_path, study)
        return study


# ---------------------------------------------------------------------------------------------- ingest
def ingest(state_dir: Optional[str] = None, shadow_dir: Optional[str] = None, run_id: Optional[str] = None,
           now_fn=utcnow, registry_root: Optional[str] = None) -> Dict[str, Any]:
    """Append the new complete forward bars of one verified snapshot to the ledger. Repeating it adds nothing.
    Refused unless study.json, the warm-up and every pinned file still match the registered manifest."""
    store = Store(state_dir)
    study, problems = check_study(store, XR.Registry(registry_root or store.study()["registry_root"]))
    if problems:
        raise I8Error("ingestion refused: " + "; ".join(problems[:6]))
    # the snapshot source is the folder the registered manifest pins; an argument may only name that same folder,
    # and anything else is refused before a snapshot is read or the ledger is touched
    pinned = study["manifest"]["i8"]["shadow_dir"]
    if shadow_dir is not None and not same_dir(shadow_dir, pinned):
        raise I8Error(f"ingestion refused: snapshot folder {os.path.abspath(shadow_dir)} is not the folder this study "
                      f"was locked on ({pinned}); nothing was read or written")
    shadow_dir = pinned
    universe = set(study["manifest"]["data_source"]["available_at_draft"])
    lock_t = parse_iso(study["lock_utc"])
    horizon_end = study["horizon_end_day"]
    rid = run_id or latest_shadow_run(shadow_dir)
    taken = run_time(rid)
    rows, rec, _ = read_snapshot(shadow_dir, rid, study["manifest"]["data_source"]["symbols"])
    files = {s: rec["data_status"][s]["sha256"] for s in rows}
    warm = _read_json(store.warmup_path)["rows"]
    warm_idx = {s: {r[0]: r for r in v} for s, v in warm.items()}
    with store.locked():
        entries, head, problems = read_chain(store.ledger_path)
        if problems:
            raise I8Error("; ".join(problems))
        have = {(e["symbol"], e["day"]): e for e in entries if e["kind"] == "bar"}
        last: Dict[str, str] = {}
        for e in entries:
            if e["kind"] == "bar":
                last[e["symbol"]] = e["day"]
        # the newest day each coin has a bar for, warm-up included: a later bar after a hole names the missing days
        known = {s: v[-1][0] for s, v in warm.items() if v}
        known.update(last)
        # an anomaly is logged once per (code, coin, day), at its first sighting: every snapshot repeats the history
        seen_anoms = {(e["code"], e.get("symbol"), e.get("day")) for e in entries if e["kind"] == "anomaly"}
        items, anoms = [], []
        counts: Dict[str, Any] = {"added": 0, "identical": 0, "warmup_region": 0, "beyond_horizon": 0}

        def anomaly(code, s, d, detail):
            key = (code, s, d)
            if key not in seen_anoms:
                seen_anoms.add(key)
                anoms.append({"kind": "anomaly", "code": code, "symbol": s, "day": d, "source_run": rid,
                              "detail": detail})
        flat = sorted((r[0], s, r) for s, rs in rows.items() for r in rs)
        for d, s, r in flat:
            if s not in universe:
                anomaly("SYMBOL_OUTSIDE_STUDY", s, None, "a coin without data at the lock is ignored")
                continue
            close_t = datetime.fromisoformat(d).replace(tzinfo=timezone.utc) + timedelta(days=1)
            vals = [float(x) for x in r[1:]]
            if close_t <= lock_t:
                counts["warmup_region"] += 1
                w = warm_idx.get(s, {}).get(d)
                if w is not None and [float(x) for x in w[1:]] != vals:
                    anomaly("WARMUP_REVISION", s, d, "a later snapshot differs from the pinned warm-up bar (the pin "
                                                     "is kept)")
                continue
            if d > horizon_end:
                counts["beyond_horizon"] += 1
                continue
            if close_t > taken:
                anomaly("INCOMPLETE_BAR", s, d, "the bar closes after the snapshot run started")
                continue
            why = bar_problem(*vals)
            if why:
                anomaly("INVALID_BAR", s, d, why)
                continue
            old = have.get((s, d))
            if old is not None:
                if [old["open"], old["high"], old["low"], old["close"], old["volume"]] == vals:
                    counts["identical"] += 1
                else:
                    anomaly("REVISION", s, d, "a later snapshot differs from the recorded bar (the first record is "
                                              "kept, nothing is rewritten)")
                continue
            if s in last and d <= last[s]:
                anomaly("LATE_BAR", s, d, f"older than the coin's last recorded bar ({last[s]}): refused")
                continue
            if s in known:                              # days skipped since the coin's previous bar: never filled in
                gap = utc_day(known[s]) + pd.Timedelta(days=1)
                while gap < utc_day(d):
                    anomaly("MISSING_BAR", s, day_of(gap), f"no bar for this day reached the ledger (the next bar "
                                                           f"recorded is {d}); that day the coin could not trade "
                                                           "and kept its previous close")
                    gap += pd.Timedelta(days=1)
            item = {"kind": "bar", "symbol": s, "day": d, "close_utc": iso(close_t), "open": vals[0],
                    "high": vals[1], "low": vals[2], "close": vals[3], "volume": vals[4],
                    "source": {"run_id": rid, "file_sha256": files[s]}}
            items.append(item)
            have[(s, d)] = item
            last[s] = known[s] = d
            counts["added"] += 1
        # coins of the fixed universe that this snapshot lacks, or whose data stops before the newest complete day
        # (capped at the horizon end): listed on every ingest, logged once per (code, coin, last day held)
        expected = min((taken - timedelta(days=1)).date().isoformat(), horizon_end)
        counts["symbols_missing"], counts["symbols_stale"] = [], []
        for s in sorted(universe):
            if s not in rows:
                counts["symbols_missing"].append(s)
                anomaly("SYMBOL_MISSING", s, known.get(s), f"absent from snapshot {rid} (bars expected through "
                                                           f"{expected}); the coin stays in the study at its last "
                                                           f"recorded close ({known.get(s)})")
            elif not rows[s] or rows[s][-1][0] < expected:
                held = rows[s][-1][0] if rows[s] else None
                counts["symbols_stale"].append(s)
                anomaly("STALE_SYMBOL", s, held, f"snapshot {rid} holds this coin only through {held}, not "
                                                 f"{expected}; it stays in the study at its last recorded close")
        new = items + anoms
        if new:
            new.append({"kind": "ingest", "source_run": rid, "bars_added": counts["added"],
                        "anomalies_added": len(anoms),
                        "run_json_sha256": _sha_file(os.path.join(shadow_dir, "runs", rid, "run.json"))})
            entries, head = append_chain(store.ledger_path, new, entries, head, iso(now_fn()))
    return {"source_run": rid, **counts, "anomalies_added": [a["code"] for a in anoms], "ledger_entries": len(entries),
            "ledger_head": head}


# ---------------------------------------------------------------------------------------------- the panel
def panel_rows(store: Store, study: Dict[str, Any], entries: List[Dict[str, Any]]) -> Dict[str, List[list]]:
    warm = _read_json(store.warmup_path)["rows"]
    rows = {s: [list(r) for r in v] for s, v in warm.items()}
    for e in entries:
        if e["kind"] == "bar":
            rows.setdefault(e["symbol"], []).append([e["day"], e["open"], e["high"], e["low"], e["close"],
                                                     e["volume"]])
    return rows


def frames_from(rows: Dict[str, List[list]], symbols: List[str], through: str) -> Dict[str, pd.DataFrame]:
    out = {}
    for s in symbols:
        r = [x for x in rows.get(s, []) if x[0] <= through]
        if not r:
            continue
        idx = pd.to_datetime([x[0] for x in r], utc=True)
        out[s] = pd.DataFrame([x[1:] for x in r], index=idx, columns=["Open", "High", "Low", "Close", "Volume"])
    return out


def snapshot_frames(frames: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """The same bars in the shadow snapshot layout that the frozen code reads (a 'timestamp' column)."""
    out = {}
    for s, f in frames.items():
        df = f.reset_index().rename(columns={"index": "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        out[s] = df[["timestamp", "Open", "High", "Low", "Close", "Volume"]]
    return out


def evaluation_end(entries: List[Dict[str, Any]], study: Dict[str, Any]) -> Optional[str]:
    """The last day on which every coin still updating has a recorded bar (capped at the horizon end)."""
    last: Dict[str, str] = {}
    for e in entries:
        if e["kind"] == "bar":
            last[e["symbol"]] = e["day"]
    if not last:
        return None
    newest = max(last.values())
    fresh = [d for d in last.values() if utc_day(d) >= utc_day(newest) - pd.Timedelta(days=STALE_DAYS)]
    end = min(fresh)
    return min(end, study["horizon_end_day"])


# ---------------------------------------------------------------------------------------------- books
class Book:
    """One arm's paper account over the evaluation days."""

    def __init__(self, equity: pd.Series, value: pd.Series, n_open: pd.Series, closed: pd.DataFrame,
                 fills: List[Dict[str, Any]], open_pos: List[Dict[str, Any]], halted_on, capital: float,
                 costs: Dict[str, float], halted_count: Optional[pd.Series] = None,
                 missed: Optional[List[Dict[str, Any]]] = None):
        self.equity, self.value, self.n_open, self.closed = equity, value, n_open, closed
        self.fills, self.open_pos, self.halted_on, self.capital, self.costs = fills, open_pos, halted_on, capital, costs
        self.halted_count = halted_count
        self.missed = list(missed or [])               # baseline allocations that could not be bought


def _limits_and_costs(account: Dict[str, Any]):
    _, _, PF, _ = _modules()
    from core.risk_manager import RiskLimits
    rk, co = account["risk"], account["costs"]
    lim = RiskLimits(risk_per_trade=rk["risk_per_trade"], max_position_pct=rk["max_position_pct"],
                     max_exposure_pct=rk["max_exposure_pct"], max_open_positions=rk["max_open_positions"],
                     max_daily_loss_pct=rk["max_daily_loss_pct"], max_drawdown_pct=rk["max_drawdown_pct"],
                     min_notional=1.0, max_cost_to_risk=co["max_cost_to_risk"], kill_switch_file="")
    return lim, PF.Costs(co["fee_per_side"], co["slippage"], co["stop_slippage"])


def _entry_costs(qty: float, fill: float, fee: float, slip: float) -> Tuple[float, float]:
    return qty * fill * fee, qty * fill * slip / (1 + slip)


def run_specialist(arm: Dict[str, Any], frames: Dict[str, pd.DataFrame], d0: str, end: str, capital: float,
                   account: Dict[str, Any]) -> Book:
    AE, _, _, _ = _modules()
    sig_coins = [s for s in arm["universe"]["signal_coins"] if s in frames]
    book = [s for s in arm["universe"]["book_coins"] if s in frames]
    panel = {s: frames[s] for s in sig_coins}
    ev = AE.Evaluator(panel, book, [], device="cpu")
    spec = {"family": arm["family"], "params": arm["params"]}
    ent, ex = ev.signals(spec)
    extra = ev._bars(spec)
    if "interval" in extra:
        raise I8Error(f"{arm['arm_id']}: intraday families are not supported")
    limits, costs = _limits_and_costs(account)
    prep = AE.PreparedBook({s: panel[s] for s in book}, d0, end)
    args = ({s: ent[s] for s in book}, {s: ex[s] for s in book}, {s: ev.atr[s] for s in book}, limits, costs)
    kw = dict(stop_atr=float(account["stop_atr"]), capital=capital, vol_cap=account["costs"]["volume_cap_of_prev_bar"],
              trail_atr=extra.get("trail_atr", 0.0), target_r=extra.get("target_r", 0.0))
    res = AE.simulate_fast(prep, *args, close_at_end=False, **kw)
    liq = AE.simulate_fast(prep, *args, close_at_end=True, **kw)
    lt = liq.trades
    opened = lt[lt["reason"] == "end_of_period"] if len(lt) else lt
    if len(lt) != len(res.trades) + len(opened):
        raise I8Error(f"{arm['arm_id']}: the liquidation pass does not extend the book (engine mismatch)")
    fee, slip = account["costs"]["fee_per_side"], account["costs"]["slippage"]
    fills, open_pos = [], []
    for t in list(res.trades.to_dict("records")) + list(opened.to_dict("records")):
        f, s_ = _entry_costs(t["qty"], t["entry"], fee, slip)
        fills.append({"pair": t["pair"], "day": day_of(t["entry_day"]), "qty": t["qty"], "fill": t["entry"],
                      "entry_fee": f, "entry_slippage": s_})
    for t in opened.to_dict("records"):
        open_pos.append({"pair": t["pair"], "entry_day": day_of(t["entry_day"]), "qty": t["qty"], "entry": t["entry"],
                         "mark": t["exit_raw"]})
    return Book(res.equity, res.exposure * res.equity, res.n_open, res.trades, fills, open_pos, res.halted_on,
                capital, account["costs"])


def run_frozen(arm: Dict[str, Any], frames: Dict[str, pd.DataFrame], d0: str, end: str, capital: float,
               account: Dict[str, Any]) -> Book:
    _, FS, _, R1 = _modules()
    fz, problems = FS.load_frozen()
    if problems:
        raise I8Error(f"{arm['arm_id']}: the frozen implementation changed ({problems})")
    name = arm["params"]["strategy"]
    if fz["fingerprints"][name] != arm["params"]["frozen_fingerprint"]:
        raise I8Error(f"{arm['arm_id']}: FROZEN.json fingerprint differs from the study's")
    snap = snapshot_frames(frames)
    uni = {s: snap[s] for s in arm["universe"]["coins"] if s in snap}
    btc_ok = R1.btc_filter(snap["BTCUSDT"])
    member, _ = R1.rs_basket(uni, btc_ok)
    closes = pd.DataFrame({s: d.set_index(pd.to_datetime(d["timestamp"], utc=True))["Close"] for s, d in uni.items()})
    ctx = {"btc_ok": btc_ok, "member": member, "closes": closes}
    fzc = copy.deepcopy(fz)
    fzc["risk_conservative"]["portfolio_capital_usdt"] = capital
    res, plog, _ = FS.portfolio_book(name, uni, ctx, fzc, d0, end)
    filled = plog[(plog["stage"] == "fill") & (plog["status"] == "filled")] if len(plog) else plog
    fills = [{"pair": r["pair"], "day": day_of(r["day"]), "qty": float(r["qty"]), "fill": float(r["fill_price"]),
              "entry_fee": float(r["entry_fee"]), "entry_slippage": float(r["slippage_cost"])}
             for r in filled.to_dict("records")]
    # a coin is held at most once at a time, so (coin, entry day) names one position
    closed = {(t["pair"], day_of(t["entry_day"])) for t in res.trades.to_dict("records")} if len(res.trades) else set()
    upto = pd.Timestamp(end, tz="UTC") - pd.Timedelta(days=1)
    last_close = {s: float(f.loc[:upto, "Close"].iloc[-1]) for s, f in frames.items() if len(f.loc[:upto])}
    open_pos = [{"pair": f["pair"], "entry_day": f["day"], "qty": f["qty"], "entry": f["fill"],
                 "mark": last_close.get(f["pair"])} for f in fills if (f["pair"], f["day"]) not in closed]
    if len(fills) != len(res.trades) + len(open_pos):
        raise I8Error(f"{arm['arm_id']}: fills and positions do not reconcile")
    return Book(res.equity, res.exposure * res.equity, res.n_open, res.trades, fills, open_pos, res.halted_on,
                capital, account["costs"])


def run_hold(arm: Dict[str, Any], frames: Dict[str, pd.DataFrame], days: pd.DatetimeIndex, capital: float,
             account: Dict[str, Any]) -> Book:
    """Buy every listed coin at the first open after the first decision close, hold, mark at each close (no exits,
    no rebalancing). The list is fixed by the study and each coin's share is exposure x capital / (coins listed):
    a coin without a bar at that open is not bought, its share stays in cash and the miss is recorded; no other
    coin's share grows to replace it."""
    fee, slip = account["costs"]["fee_per_side"], account["costs"]["slippage"]
    d0 = days[0]
    coins = list(arm["params"]["coins"])
    fills, qty, missed = [], {}, []
    cash = capital
    if len(days) > 1 and coins:
        d1 = days[1]
        each = arm["params"]["exposure"] * capital / len(coins)
        for s in coins:
            if s not in frames or d1 not in frames[s].index:
                missed.append({"pair": s, "day": day_of(d1), "share_usdt": each,
                               "reason": f"no bar at the first fill open ({day_of(d1)}): not bought; the share "
                                         "stays in cash"})
                continue
            o = float(frames[s].loc[d1, "Open"])
            fill = o * (1 + slip)
            q = each / fill
            f = q * fill * fee
            cash -= q * fill + f
            qty[s] = q
            fills.append({"pair": s, "day": day_of(d1), "qty": q, "fill": fill, "entry_fee": f,
                          "entry_slippage": q * (fill - o)})
    eq, val, n = [], [], []
    last: Dict[str, float] = {}
    for d in days:
        for s in qty:
            if d in frames[s].index:
                last[s] = float(frames[s].loc[d, "Close"])
        v = sum(q * last[s] for s, q in qty.items() if s in last) if d > d0 else 0.0
        eq.append((cash if d > d0 else capital) + v)
        val.append(v)
        n.append(len(qty) if d > d0 else 0)
    open_pos = [{"pair": s, "entry_day": f["day"], "qty": f["qty"], "entry": f["fill"], "mark": last.get(s)}
                for s, f in zip(qty, fills)]
    return Book(pd.Series(eq, index=days), pd.Series(val, index=days), pd.Series(n, index=days), pd.DataFrame(),
                fills, open_pos, None, capital, account["costs"], missed=missed)


def run_cash(days: pd.DatetimeIndex, capital: float, account: Dict[str, Any]) -> Book:
    z = pd.Series(0.0, index=days)
    return Book(pd.Series(capital, index=days, dtype=float), z, z.astype(int), pd.DataFrame(), [], [], None, capital,
                account["costs"])


def run_arm(arm: Dict[str, Any], arms: Dict[str, Dict[str, Any]], frames: Dict[str, pd.DataFrame],
            days: pd.DatetimeIndex, d0: str, end: str, capital: float, account: Dict[str, Any]) -> Book:
    if arm["kind"] == "specialist":
        b = run_specialist(arm, frames, d0, end, capital, account)
    elif arm["kind"] == "frozen":
        b = run_frozen(arm, frames, d0, end, capital, account)
    elif arm["family"] == "baseline_cash":
        return run_cash(days, capital, account)
    elif arm["family"] == "baseline_hold":
        return run_hold(arm, frames, days, capital, account)
    elif arm["kind"] == "ensemble":
        members = arm["params"]["members"]
        sleeves = [run_arm(arms[m], arms, frames, days, d0, end, capital / len(members), account) for m in members]
        eq = sum(s.equity for s in sleeves)
        halted = sum(pd.Series([s.halted_on is not None and d >= s.halted_on for d in days], index=days).astype(int)
                     for s in sleeves)
        closed = [s.closed.assign(sleeve=m) for s, m in zip(sleeves, members) if len(s.closed)]
        return Book(eq, sum(s.value for s in sleeves), sum(s.n_open for s in sleeves),
                    pd.concat(closed, ignore_index=True) if closed else pd.DataFrame(),
                    [dict(f, sleeve=m) for s, m in zip(sleeves, members) for f in s.fills],
                    [dict(p, sleeve=m) for s, m in zip(sleeves, members) for p in s.open_pos],
                    None, capital, account["costs"], halted_count=halted)
    else:
        raise I8Error(f"unknown arm kind {arm['kind']}")
    return Book(b.equity.reindex(days).ffill().fillna(capital), b.value.reindex(days).ffill().fillna(0.0),
                b.n_open.reindex(days).ffill().fillna(0).astype(int), b.closed, b.fills, b.open_pos, b.halted_on,
                capital, account["costs"])


# ---------------------------------------------------------------------------------------------- measurement
def closing_rate(costs: Dict[str, float]) -> float:
    """Share of a position's close value lost to closing it at the close: slippage, then the fee on the fill."""
    s, f = costs["slippage"], costs["fee_per_side"]
    return s + f - s * f


def daily_table(b: Book) -> pd.DataFrame:
    k = closing_rate(b.costs)
    t = pd.DataFrame({"equity_mtm": b.equity.astype(float), "position_value": b.value.astype(float)})
    t["exposure"] = np.where(t["equity_mtm"] > 0, t["position_value"] / t["equity_mtm"], 0.0)
    t["n_open"] = b.n_open.astype(int)
    t["closing_cost_est"] = t["position_value"] * k
    t["equity_liq"] = t["equity_mtm"] - t["closing_cost_est"]
    t["drawdown_mtm_pct"] = (1 - t["equity_mtm"] / t["equity_mtm"].cummax()) * 100
    t["drawdown_liq_pct"] = (1 - t["equity_liq"] / t["equity_liq"].cummax()) * 100
    t["external_flow"] = 0.0
    if b.halted_count is not None:
        t["halted_sleeves"] = b.halted_count.astype(int)
    else:
        t["halted"] = [b.halted_on is not None and d >= b.halted_on for d in t.index]
    return t


def summary(b: Book, t: pd.DataFrame) -> Dict[str, Any]:
    c = b.closed
    exit_fee = float(c["exit_fee"].sum()) if len(c) else 0.0
    exit_slip = float((c["qty"] * (c["exit_raw"] - c["exit"])).sum()) if len(c) else 0.0
    entry_fee = float(sum(f["entry_fee"] for f in b.fills))
    entry_slip = float(sum(f["entry_slippage"] for f in b.fills))
    realised = float(c["pnl"].sum()) if len(c) else 0.0
    end_mtm, end_liq = float(t["equity_mtm"].iloc[-1]), float(t["equity_liq"].iloc[-1])
    net_mtm = end_mtm - b.capital
    fees, slip = entry_fee + exit_fee, entry_slip + exit_slip
    return {"capital_usdt": b.capital, "equity_mtm_end": end_mtm, "equity_liq_end": end_liq,
            "net_pnl_mtm": net_mtm, "net_pnl_liq": end_liq - b.capital, "gross_pnl": net_mtm + fees + slip,
            "fees_paid": fees, "slippage_paid": slip, "estimated_closing_costs": float(t["closing_cost_est"].iloc[-1]),
            "realised_pnl": realised, "unrealised_pnl": net_mtm - realised,
            "external_cash_flows": float(t["external_flow"].sum()),
            "return_liq_pct": (end_liq / b.capital - 1) * 100,
            "exposure_avg_pct": float(t["exposure"].mean() * 100), "exposure_max_pct": float(t["exposure"].max() * 100),
            "max_drawdown_mtm_pct": float(t["drawdown_mtm_pct"].max()),
            "max_drawdown_liq_pct": float(t["drawdown_liq_pct"].max()),
            "positions_closed": int(len(c)), "positions_open": int(len(b.open_pos)),
            "wins_closed": int((c["pnl"] > 0).sum()) if len(c) else 0,
            "halted_on": day_of(b.halted_on) if b.halted_on is not None else None,
            "stale_valued_position_days": int(t["stale_valued_count"].sum()) if "stale_valued_count" in t else 0,
            "stale_valued_coins": sorted({x.split(":")[-1] for row in t["stale_valued"] for x in row})
            if "stale_valued" in t else [],
            "missed_allocations": len(b.missed), "missed_allocation_usdt": float(sum(m["share_usdt"] for m in b.missed)),
            "days": int(len(t)), "first_day": day_of(t.index[0]), "last_day": day_of(t.index[-1])}


def held_positions(b: Book, days: pd.DatetimeIndex) -> List[List[Tuple[str, str]]]:
    """(label, coin) of every position held at each day's close, rebuilt from the book's fills and closed trades.
    A position closed during a day is not held at that day's close; a sleeve's positions carry the sleeve's name."""
    exits = {}
    for t in (b.closed.to_dict("records") if len(b.closed) else []):
        exits[(t.get("sleeve"), t["pair"], day_of(t["entry_day"]))] = utc_day(day_of(t["exit_day"]))
    out: List[List[Tuple[str, str]]] = [[] for _ in days]
    for f in b.fills:
        sleeve = f.get("sleeve")
        start, end = utc_day(f["day"]), exits.get((sleeve, f["pair"], f["day"]))
        label = f"{sleeve}:{f['pair']}" if sleeve else f["pair"]
        for i, d in enumerate(days):
            if d >= start and (end is None or d < end):
                out[i].append((label, f["pair"]))
    return out


def windows(t: pd.DataFrame, length: int, traded_days: set) -> List[Dict[str, Any]]:
    """Non-overlapping windows from the first decision close: window k runs from the close of day
    d0 + length*(k-1) to the close of day d0 + length*k, complete only when that day is evaluated."""
    out, d0, last = [], t.index[0], t.index[-1]
    k = 1
    while d0 + pd.Timedelta(days=length * k) <= last:
        a, b = d0 + pd.Timedelta(days=length * (k - 1)), d0 + pd.Timedelta(days=length * k)
        sa, sb = float(t["equity_liq"].asof(a)), float(t["equity_liq"].asof(b))
        inside = t[(t.index > a) & (t.index <= b)]
        flows = float(inside["external_flow"].sum())
        halted = bool(inside["halted"].any()) if "halted" in inside else bool((inside["halted_sleeves"] > 0).any())
        traded = bool((inside["n_open"] > 0).any()) or any(a < d <= b for d in traded_days)
        out.append({"k": k, "from_close_of": day_of(a), "to_close_of": day_of(b), "start_liq": sa, "end_liq": sb,
                    "net": sb - sa - flows, "external_flow": flows, "halted": halted, "traded": traded})
        k += 1
    return out


def claim_gate(spec: Dict[str, Any], arm_id: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[float],
                                                                      Dict[str, Any]]:
    """(claim, reason, effective level, details). A claim or reason is returned when the claim must be withheld: the
    objective is not authorised, its claim family is not valid, or the arm is not in the family. The effective level
    is derived here, from the family's exact arm ids, every time a claim is evaluated."""
    if not spec.get("authorised"):
        return NOT_AUTHORISED, "claims withheld: " + "; ".join(spec.get("missing") or ["no valid definition"]), \
            None, {}
    fam = spec.get("claim_family")
    try:
        eff = effective_confidence(spec["confidence_level"], fam)
    except (I8Error, TypeError, ValueError, KeyError):
        return WITHHELD, "claims withheld: no valid claim family", None, {}
    info = {"multiplicity": fam["method"], "claim_family": list(fam["arms"]), "claim_family_size": len(fam["arms"]),
            "confidence_level": float(spec["confidence_level"]), "effective_confidence_level": eff}
    if arm_id not in fam["arms"]:
        return WITHHELD, "this arm is not in the objective's preregistered claim family", eff, info
    return None, None, eff, info


def objective_a(wins: List[Dict[str, Any]], spec: Dict[str, Any], at_horizon: bool,
                arm_id: Optional[str] = None) -> Dict[str, Any]:
    n = len(wins)
    pos = sum(1 for w in wins if w["net"] > 0)
    out = {"windows_complete": n, "positive": pos, "share_positive": pos / n if n else None,
           "halt_windows": sum(w["halted"] for w in wins), "no_trade_windows": sum(not w["traded"] for w in wins),
           "owner_target_lower_bound": OWNER_TARGET_A}
    claim, reason, eff, info = claim_gate(spec, arm_id)
    out.update(info)
    if claim is not None:
        out.update(claim=claim, reason=reason, lower_bound=None)
        return out
    thr = float(spec["outcome_threshold_usdt"]) + float(spec["operating_costs_usdt_per_window"])
    k = m = 0
    for w in wins:
        rule = None
        if w["halted"]:
            rule = spec["halt_window_rule"]
        elif not w["traded"]:
            rule = spec["no_trade_window_rule"]
        if rule == "excluded":
            continue
        m += 1
        if rule == "counts_as_failure":
            continue
        k += w["net"] > thr
    lb = clopper_pearson_lower(k, m, eff) if m else None
    out.update(windows_counted=m, successes_counted=k, lower_bound=lb)
    if m < int(spec["min_windows"]):
        out["claim"] = INSUFFICIENT
    elif not at_horizon:
        out["claim"] = f"{INTERIM}: the decision is taken only at the horizon end"
    else:
        out["claim"] = "PASS" if lb is not None and lb >= OWNER_TARGET_A else "FAIL"
    return out


def objective_b(wins: List[Dict[str, Any]], spec: Dict[str, Any], capital: float, at_horizon: bool,
                arm_id: Optional[str] = None) -> Dict[str, Any]:
    principal = float(spec["principal_usdt"]) if spec.get("principal_usdt") else capital
    r = [w["net"] / principal for w in wins]
    n = len(r)
    out = {"weeks_complete": n, "principal_usdt": principal,
           "principal_basis": spec.get("principal_definition") or spec["principal_fallback"],
           "mean_weekly_return_pct": float(np.mean(r) * 100) if n else None,
           "median_weekly_return_pct": float(np.median(r) * 100) if n else None,
           "best_week_pct": float(max(r) * 100) if n else None, "worst_week_pct": float(min(r) * 100) if n else None}
    for lvl in OWNER_LEVELS_B:
        cnt = sum(1 for x in r if x >= lvl)
        out[f"weeks_ge_{int(lvl * 100)}pct"] = cnt
        out[f"share_ge_{int(lvl * 100)}pct"] = cnt / n if n else None
    claim, reason, eff, info = claim_gate(spec, arm_id)
    out.update(info)
    if claim is not None:
        out.update(claim=claim, reason=reason, lower_bound=None)
        return out
    rule = spec["acceptance_rule"]
    lvl = float(rule["weekly_return_at_least"])
    cnt = sum(1 for x in r if x >= lvl)
    lb = clopper_pearson_lower(cnt, n, eff) if n else None
    out.update(acceptance_level=lvl, lower_bound=lb)
    if n < int(spec["min_weeks"]):
        out["claim"] = INSUFFICIENT
    elif not at_horizon:
        out["claim"] = f"{INTERIM}: the decision is taken only at the horizon end"
    else:
        out["claim"] = "PASS" if lb is not None and lb >= float(rule["min_probability_lower_bound"]) else "FAIL"
    return out


def trades_json(c: pd.DataFrame) -> List[Dict[str, Any]]:
    keep = ["pair", "entry_day", "exit_day", "entry", "exit", "exit_raw", "exit_fee", "stop", "initial_risk", "qty",
            "pnl", "r", "reason", "sleeve"]
    return [_clean({k: v for k, v in rec.items() if k in keep}) for rec in c.to_dict("records")] if len(c) else []


def compute(store: Store, study: Dict[str, Any], entries: List[Dict[str, Any]], through: str) -> Dict[str, Any]:
    man = study["manifest"]["i8"]
    account = man["account"]
    arms = {a["arm_id"]: a for a in man["arms"]}
    rows = panel_rows(store, study, entries)
    symbols = study["manifest"]["data_source"]["available_at_draft"]
    frames = frames_from(rows, symbols, through)
    d0 = study["first_decision_day"]
    end = (utc_day(through) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    days = pd.date_range(utc_day(d0), utc_day(through), freq="D")
    at_h = through >= study["horizon_end_day"]
    out = {}
    for aid, arm in arms.items():
        b = run_arm(arm, arms, frames, days, d0, end, account["capital_usdt"], account)
        t = daily_table(b)
        # holdings valued at an earlier close because their coin has no bar that day (valuation policy unchanged)
        held = held_positions(b, days)
        stale = [sorted(lbl for lbl, coin in held[i] if d not in frames[coin].index) for i, d in enumerate(days)]
        t["stale_valued"] = pd.Series(stale, index=t.index, dtype=object)
        t["stale_valued_count"] = [len(x) for x in stale]
        traded = {utc_day(f["day"]) for f in b.fills}
        if len(b.closed):
            traded |= {pd.Timestamp(x) for x in b.closed["exit_day"]}
        fort, week = windows(t, FORTNIGHT, traded), windows(t, WEEK, traded)
        out[aid] = {"kind": arm["kind"], "summary": _clean(summary(b, t)),
                    "objective_A": _clean(objective_a(fort, man["objectives"]["A"], at_h, aid)),
                    "objective_B": _clean(objective_b(week, man["objectives"]["B"], account["capital_usdt"], at_h,
                                                      aid)),
                    "fortnights": _clean(fort), "weeks": _clean(week),
                    "daily": [_clean({"day": day_of(d), **row}) for d, row in t.to_dict("index").items()],
                    "trades_closed": trades_json(b.closed), "positions_open": _clean(b.open_pos),
                    "missed_allocations": _clean(b.missed)}
    return out


def evidence(entries: List[Dict[str, Any]], frames: Dict[str, pd.DataFrame], symbols: List[str], d0: str,
             through: str) -> Dict[str, Any]:
    """The data gaps behind a run, all from the ledger: every coin-day of the evaluation window without a bar
    (the coin could not trade and kept its previous close) and every anomaly the ledger recorded."""
    days = pd.date_range(utc_day(d0), utc_day(through), freq="D")
    gaps = {}
    for s in symbols:
        idx = frames[s].index if s in frames else pd.DatetimeIndex([], tz="UTC")
        have = set(idx)
        missing = [day_of(d) for d in days if d not in have]
        if missing:
            last_bar = day_of(idx.max()) if len(idx) else None
            gaps[s] = {"missing_days": missing, "count": len(missing), "last_bar": last_bar,
                       "stale_at_end": last_bar is None or last_bar < through}
    anomalies = [e for e in entries if e["kind"] == "anomaly"]
    by_code: Dict[str, int] = {}
    for e in anomalies:
        by_code[e["code"]] = by_code.get(e["code"], 0) + 1
    return {"evaluation_days": len(days), "coins_with_missing_days": gaps,
            "ledger_anomalies_by_code": dict(sorted(by_code.items())),
            "ledger_anomalies": [{k: e.get(k) for k in ("seq", "code", "symbol", "day", "source_run")}
                                 for e in anomalies]}


def results_doc(store: Store, study: Dict[str, Any], entries: List[Dict[str, Any]], head: str,
                through: str) -> Dict[str, Any]:
    """The one way a run's results are built (update, verify and finalise all use it, so bytes compare exactly)."""
    symbols = study["manifest"]["data_source"]["available_at_draft"]
    frames = frames_from(panel_rows(store, study, entries), symbols, through)
    return {"schema": SCHEMA, "study_id": study["study_id"], "ledger_seq": len(entries), "ledger_head": head,
            "evaluated_from": study["first_decision_day"], "evaluated_through": through,
            "arms": compute(store, study, entries, through),
            "evidence": evidence(entries, frames, symbols, study["first_decision_day"], through)}


# ---------------------------------------------------------------------------------------------- verification
BOUND_FIELDS = ("first_decision_day", "horizon_end_day", "protocol_id", "warmup_sha256", "implementation_sha256",
                "shadow_dir")


def check_study(store: Store, reg: Optional[XR.Registry] = None) -> Tuple[Dict[str, Any], List[str]]:
    """(study, problems). The manifest the registry locked is the only authority. study.json is a local copy, so each
    operational field ingest, update and finalise use (BOUND_FIELDS, the lock times and the arm-to-experiment
    mapping) must equal what that manifest and the registry's experiments say, and the pinned files and the
    warm-up are checked against the manifest's own values, never against study.json's."""
    study = store.study()
    problems: List[str] = []
    reg = reg or XR.Registry(study["registry_root"])
    v = reg.scan()
    problems += [f"registry: {p}" for p in v.problems]
    st = v.studies.get(study.get("study_id"))
    man = study.get("manifest")
    if st is None:
        return study, problems + [f"registry: study {study.get('study_id')} not found"]
    if not isinstance(man, dict) or st["manifest_sha"] != study.get("study_manifest_sha") \
            or manifest_sha(man) != st["manifest_sha"]:
        return study, problems + ["study.json does not match the study the registry locked (altered); nothing in it "
                                  "is used"]
    if st["lock_utc"] != study.get("lock_utc") or st["observations_from"] != study.get("observations_from"):
        problems.append("study.json's lock time differs from the registry's")
    i8, hz = man.get("i8") or {}, man.get("horizon") or {}
    registered = {"first_decision_day": hz.get("first_decision_day"), "horizon_end_day": hz.get("horizon_end_day"),
                  "protocol_id": man.get("protocol_id"), "warmup_sha256": (i8.get("warmup") or {}).get("sha256"),
                  "implementation_sha256": i8.get("implementation_sha256"), "shadow_dir": i8.get("shadow_dir")}
    for k in BOUND_FIELDS:
        if registered[k] is None or study.get(k) != registered[k]:
            problems.append(f"study.json's {k} differs from the registered manifest")
    obs = parse_iso(st["observations_from"])
    if obs is None or hz.get("first_decision_day") != (obs - timedelta(days=1)).date().isoformat():
        problems.append("the registered first decision day is not the bar that closes at observations_from")
    try:
        end = (utc_day(hz["first_decision_day"]) + pd.Timedelta(days=int(hz["days"]))).strftime("%Y-%m-%d")
        if hz.get("horizon_end_day") != end:
            problems.append("the registered horizon end does not follow from its first decision day and length")
    except (KeyError, TypeError, ValueError):
        problems.append("the registered horizon is malformed")
    pins = registered["implementation_sha256"] or {}
    if sorted(pins) != IMPLEMENTATION:
        problems.append("the registered implementation pins do not cover exactly the implementing files")
    impl = implementation_hashes()
    changed = sorted(k for k in IMPLEMENTATION if impl.get(k) != pins.get(k))
    if changed:
        problems.append(f"implementing files changed since the lock: {changed} (tracking refused; a new strategy "
                        "version needs a new study)")
    if not os.path.exists(store.warmup_path) or _sha_file(store.warmup_path) != registered["warmup_sha256"]:
        problems.append("warmup.json is missing or differs from the registered warm-up pin")
    # the exact arm-to-experiment mapping: the registered arms, each mapped to its own registered experiment, and
    # no other experiment in the study
    marms = {a["arm_id"]: a for a in i8.get("arms", [])}
    tarms = study.get("arms") if isinstance(study.get("arms"), list) else []
    ids, exps = [a.get("arm_id") for a in tarms], [a.get("exp_id") for a in tarms]
    if sorted(map(str, ids)) != sorted(marms) or len(set(ids)) != len(ids):
        problems.append("study.json's arms are not exactly the registered arms")
    in_study = sorted(x for x, e in v.experiments.items() if e.get("study_id") == study["study_id"])
    if sorted(map(str, exps)) != in_study or len(set(exps)) != len(exps):
        problems.append("study.json's arm-to-experiment mapping is not exactly the study's registered experiments")
    exp_of = {a.get("arm_id"): a.get("exp_id") for a in tarms}
    for a in tarms:
        ma, e = marms.get(a.get("arm_id")), v.experiments.get(a.get("exp_id"))
        em = v.manifests.get(e["manifest_sha"]) if e else None
        ok = (ma is not None and e is not None and em is not None and e.get("study_id") == study["study_id"]
              and e["evidence_class"] == XR.FORWARD and e["data_role"] == XR.NEW
              and a.get("candidate_key") == ma["candidate_key"] == e["candidate_key"]
              and a.get("fingerprint") == ma.get("fingerprint") == em.get("arm_fingerprint")
              and em.get("arm_id") == a.get("arm_id"))
        if ok and ma["kind"] == "ensemble":
            ok = list(e.get("depends_on") or []) == [exp_of.get(m) for m in ma["params"]["members"]]
        if not ok:
            problems.append(f"{a.get('arm_id')}: its mapping to {a.get('exp_id')} does not match the registered arm "
                            "and experiment")
    return study, problems


def check_ledger(entries: List[Dict[str, Any]], study: Dict[str, Any]) -> List[str]:
    problems, last = [], {}
    lock_t = parse_iso(study["lock_utc"])
    for e in entries:
        if e["kind"] != "bar":
            continue
        close_t = parse_iso(e["close_utc"])
        if close_t is None or close_t <= lock_t:
            problems.append(f"ledger {e['symbol']} {e['day']}: closes at or before the lock")
        if close_t is not None and close_t > run_time(e["source"]["run_id"]):
            problems.append(f"ledger {e['symbol']} {e['day']}: closes after its snapshot was taken")
        if e["symbol"] in last and e["day"] <= last[e["symbol"]]:
            problems.append(f"ledger {e['symbol']} {e['day']}: duplicate or out of order")
        if e["day"] > study["horizon_end_day"]:
            problems.append(f"ledger {e['symbol']} {e['day']}: beyond the horizon end")
        last[e["symbol"]] = e["day"]
    return problems


def _permits(reg: XR.Registry, study: Dict[str, Any]) -> None:
    for a in study["arms"]:
        permit = reg.issue_permit(a["exp_id"], "evaluate")
        reg.check_permit(permit, a["candidate_key"])


def update(state_dir: Optional[str] = None, registry_root: Optional[str] = None, now_fn=utcnow) -> Dict[str, Any]:
    """Recompute every arm from the warm-up and the ledger; write one run per ledger head and the reports."""
    store = Store(state_dir)
    reg = XR.Registry(registry_root or store.study()["registry_root"])
    with store.locked():                                    # one update or ingest at a time, from read to write
        study, problems = check_study(store, reg)
        entries, head, lp = read_chain(store.ledger_path)
        runs, rhead, rp = read_chain(store.runs_path)
        problems += lp + rp + check_ledger(entries, study)
        if problems:
            raise I8Error("update refused: " + "; ".join(problems[:6]))
        try:
            _permits(reg, study)
        except XR.RegistryError as e:
            raise I8Error(f"update refused: {e}") from None
        through = evaluation_end(entries, study)
        if through is None or through < study["first_decision_day"]:
            return {"status": "waiting",
                    "detail": f"no forward bar yet (first decision bar {study['first_decision_day']})"}
        key = f"{len(entries):06d}-{head[:12]}"
        rdir = os.path.join(store.root, "runs", key)
        results = results_doc(store, study, entries, head, through)
        data = json_bytes(results)
        rec_path = os.path.join(rdir, "run.json")
        if os.path.exists(rec_path):
            if _read_json(rec_path).get("results_sha256") != sha256_bytes(data):
                raise I8Error(f"run {key} exists with different results: the recomputation is not reproducible")
            return {"status": "unchanged", "run": key, "evaluated_through": through}
        if os.path.isdir(rdir):                             # an interrupted run (no run.json): set aside, then redo
            aside = os.path.join(store.root, "runs_incomplete")
            os.makedirs(aside, exist_ok=True)
            os.replace(rdir, os.path.join(aside, f"{key}-{now_fn().strftime('%Y%m%dT%H%M%S%fZ')}"))
        anomalies = retrospective(store, runs, results)
        status = "ok" if not anomalies else "STOPPED"
        write_once_bytes(os.path.join(rdir, "results.json"), data)
        rec = {"schema": SCHEMA, "kind": "run", "run": key, "status": status, "study_id": study["study_id"],
               "ledger_seq": len(entries), "ledger_head": head, "evaluated_through": through,
               "results_sha256": sha256_bytes(data), "implementation_sha256": study["implementation_sha256"],
               "anomalies": anomalies, "computed_utc": iso(now_fn()), "label": LABEL}
        _write_once_json(rec_path, rec)
        append_chain(store.runs_path, [{"kind": "run", "run": key, "status": status, "evaluated_through": through,
                                        "results_sha256": rec["results_sha256"]}], runs, rhead, iso(now_fn()))
        if status == "ok":
            write_report(store, study, results, key)
    return {"status": status, "run": key, "evaluated_through": through, "anomalies": anomalies}


def retrospective(store: Store, runs: List[Dict[str, Any]], results: Dict[str, Any]) -> List[str]:
    """Every day an earlier ok run reported must be reported identically now."""
    prev = next((r for r in reversed(runs) if r.get("kind") == "run" and r["status"] == "ok"), None)
    if prev is None:
        return []
    old = _read_json(os.path.join(store.root, "runs", prev["run"], "results.json"))
    cut = old["evaluated_through"]
    issues = []
    for aid, a in old["arms"].items():
        new = results["arms"].get(aid)
        if new is None:
            issues.append(f"RETROSPECTIVE_CHANGE: arm {aid} disappeared")
            continue
        olds = [canonical(r) for r in a["daily"] if r["day"] <= cut]
        news = [canonical(r) for r in new["daily"] if r["day"] <= cut]
        if olds != news:
            issues.append(f"RETROSPECTIVE_CHANGE: arm {aid} results up to {cut} differ from run {prev['run']}")
    return issues


def verify(state_dir: Optional[str] = None, registry_root: Optional[str] = None, recompute: bool = True,
           checkpoints=()) -> Dict[str, Any]:
    store = Store(state_dir)
    reg = XR.Registry(registry_root or store.study()["registry_root"])
    study, problems = check_study(store, reg)
    rv = reg.verify(checkpoints)
    problems += [f"registry: {p}" for p in rv["problems"] if f"registry: {p}" not in problems]
    entries, head, lp = read_chain(store.ledger_path)
    problems += lp + check_ledger(entries, study)
    runs, rhead, rp = read_chain(store.runs_path)
    problems += rp
    warnings = [f"{e['code']} {e.get('symbol')} {e.get('day')}: {e['detail']}" for e in entries
                if e["kind"] == "anomaly"]
    for r in runs:
        if r.get("kind") != "run":
            continue
        p = os.path.join(store.root, "runs", r["run"], "results.json")
        if not os.path.exists(p) or _sha_file(p) != r["results_sha256"]:
            problems.append(f"run {r['run']}: results.json missing or altered")
        rp_ = os.path.join(store.root, "runs", r["run"], "run.json")
        try:
            rrec = _read_json(rp_)
        except (OSError, ValueError):
            rrec = {}
        if rrec.get("results_sha256") != r["results_sha256"] or rrec.get("status") != r["status"]:
            problems.append(f"run {r['run']}: run.json missing or altered")
        if r["status"] != "ok":
            warnings.append(f"run {r['run']} stopped")
    recomputed = None
    last_ok = next((r for r in reversed(runs) if r.get("kind") == "run" and r["status"] == "ok"), None)
    if recompute and last_ok and not problems:
        old = _read_json(os.path.join(store.root, "runs", last_ok["run"], "results.json"))
        upto = [e for e in entries if e["seq"] <= old["ledger_seq"]]
        new = results_doc(store, study, upto, old["ledger_head"], old["evaluated_through"])
        recomputed = sha256_bytes(json_bytes(new)) == last_ok["results_sha256"]
        if not recomputed:
            problems.append(f"run {last_ok['run']}: recomputation from the ledger does not reproduce its results")
    return {"ok": not problems, "problems": problems, "warnings": warnings, "study_id": study["study_id"],
            "ledger_entries": len(entries), "ledger_bars": sum(1 for e in entries if e["kind"] == "bar"),
            "ledger_head": head, "runs": sum(1 for r in runs if r.get("kind") == "run"),
            "latest_run_recomputed_identically": recomputed, "registry_entries": rv["entries"]}


def outcome_payload(study: Dict[str, Any], res: Dict[str, Any], results_sha: str, run_key: str,
                    arm_id: str) -> Dict[str, Any]:
    r = res["arms"][arm_id]
    return {"study_id": study["study_id"], "arm_id": arm_id, "run": run_key, "results_sha256": results_sha,
            "evaluated_through": res["evaluated_through"], "summary": r["summary"],
            "objective_A": r["objective_A"], "objective_B": r["objective_B"]}


def finalise(state_dir: Optional[str] = None, registry_root: Optional[str] = None) -> Dict[str, Any]:
    """After the horizon end: record each arm's outcome (completed, with its final results) in the registry.

    Fail-closed. Only the latest run is used, and only if it is ok, reaches the horizon end and is keyed to the
    current ledger; its results file is read once, and exactly those bytes must match the hashes in the run index
    and run.json and reproduce byte for byte from the ledger. The outcomes are built from those same bytes. Every
    check, including that no arm already holds a different outcome, happens before the first registry write, so a
    refusal writes nothing; a repeat after an interrupted finalisation writes only the outcomes still missing."""
    store = Store(state_dir)
    reg = XR.Registry(registry_root or store.study()["registry_root"])
    with store.locked():
        study, problems = check_study(store, reg)
        entries, head, lp = read_chain(store.ledger_path)
        runs, _, rp = read_chain(store.runs_path)
        problems += lp + rp + check_ledger(entries, study)
        latest = next((r for r in reversed(runs) if r.get("kind") == "run"), None)
        if latest is None:
            problems.append("no run has been made")
        else:
            if latest["status"] != "ok":
                problems.append(f"the latest run {latest['run']} is {latest['status']} (stopped)")
            if latest["evaluated_through"] != study["horizon_end_day"]:
                problems.append(f"the latest run reaches {latest['evaluated_through']}, not the horizon end "
                                f"{study['horizon_end_day']}")
            if latest["run"] != f"{len(entries):06d}-{head[:12]}":
                problems.append(f"the latest run {latest['run']} is stale: the ledger changed after it (run 'update')")
        if problems:
            raise I8Error("finalise refused (nothing written): " + "; ".join(problems[:6]))
        rdir = os.path.join(store.root, "runs", latest["run"])
        try:
            with open(os.path.join(rdir, "results.json"), "rb") as f:
                data = f.read()                     # read once: exactly these bytes are verified and then published
            rec = _read_json(os.path.join(rdir, "run.json"))
        except (OSError, ValueError) as e:
            raise I8Error(f"finalise refused (nothing written): the latest run's files are unreadable "
                          f"({e.__class__.__name__})") from None
        sha = sha256_bytes(data)
        if sha != latest["results_sha256"] or rec.get("results_sha256") != sha:
            problems.append("results.json does not match the hashes recorded for the run (altered)")
        if rec.get("status") != "ok" or rec.get("run") != latest["run"] or rec.get("ledger_seq") != len(entries) \
                or rec.get("ledger_head") != head or rec.get("evaluated_through") != latest["evaluated_through"]:
            problems.append("run.json does not describe this run on the current ledger (altered or stale)")
        try:
            res = json.loads(data)
        except ValueError:
            res = {}
            problems.append("results.json is not valid JSON")
        if not problems and set(res.get("arms", {})) != {a["arm_id"] for a in study["arms"]}:
            problems.append("the results do not hold exactly the study's arms")
        if not problems and json_bytes(results_doc(store, study, entries, head, latest["evaluated_through"])) != data:
            problems.append("the results do not reproduce byte for byte from the ledger")
        if problems:
            raise I8Error("finalise refused (nothing written): " + "; ".join(problems))
        payloads = {a["arm_id"]: outcome_payload(study, res, sha, latest["run"], a["arm_id"]) for a in study["arms"]}
        v = reg.view()
        todo, already = [], []
        for a in study["arms"]:
            old = v.outcomes.get(a["exp_id"])
            if old is None:
                todo.append(a)
            elif old["status"] == "completed" and old.get("result_sha") == manifest_sha(payloads[a["arm_id"]]):
                already.append(a["arm_id"])
            else:
                problems.append(f"{a['arm_id']}: {a['exp_id']} already holds a different outcome")
        if problems:
            raise I8Error("finalise refused (nothing written): " + "; ".join(problems))
        done = {}
        for a in todo:
            done[a["arm_id"]] = reg.record_outcome(a["exp_id"], "completed", payloads[a["arm_id"]])["seq"]
    return {"finalised": done, "already_recorded": already, "run": latest["run"], "results_sha256": sha}


# ---------------------------------------------------------------------------------------------- reports
def _f(x, nd=2, pct=False):
    if x is None:
        return "n/a"
    return f"{x:+.{nd}f}%" if pct else f"{x:,.{nd}f}"


def write_report(store: Store, study: Dict[str, Any], results: Dict[str, Any], key: str) -> str:
    man = study["manifest"]["i8"]
    L = [f"# OF2 I8-lite forward study ({STUDY_VERSION}): run {key}\n", f"**{LABEL}**\n",
         f"- Study `{study['study_id']}` locked {study['lock_utc']} (registry clock); observations from "
         f"{study['observations_from']}; first decision bar {study['first_decision_day']}; horizon end "
         f"{study['horizon_end_day']}",
         f"- Evaluated through UTC day **{results['evaluated_through']}**; ledger entries {results['ledger_seq']} "
         f"(head `{results['ledger_head'][:16]}`)",
         f"- Protocol `{study['protocol_id'][:16]}`; study manifest `{study['study_manifest_sha'][:16]}`",
         "- Every arm: the same ledger, days, information, costs and limits; capital "
         f"{man['account']['capital_usdt']:,.0f} USDT (paper); no external cash flows.\n",
         "## Arms\n", "| arm | kind | evidence status | Objective A family | Objective B family |", "|---|---|---|---|---|"]
    fam = {k: set((man["objectives"][k].get("claim_family") or {}).get("arms", [])) for k in ("A", "B")}
    for arm in man["arms"]:
        label = (arm.get("record", {}).get("evidence_label") if arm["kind"] == "specialist" else
                 {"frozen": "frozen research candidate; not approved for trading",
                  "ensemble": "static ensemble (not learned)", "baseline": "baseline (comparator)"}[arm["kind"]])
        L.append(f"| {arm['arm_id']} | {arm['kind']} | {label} | {'yes' if arm['arm_id'] in fam['A'] else 'no'} | "
                 f"{'yes' if arm['arm_id'] in fam['B'] else 'no'} |")
    L += ["", "## Accounts (net liquidation value: positions at the close less estimated closing costs)\n",
         "| arm | net P&L (liq) | gross P&L | fees | slippage | est. closing | unrealised | max DD (liq) | "
         "avg exposure | closed / open |", "|---|---|---|---|---|---|---|---|---|---|"]
    for aid, a in results["arms"].items():
        s = a["summary"]
        L.append(f"| {aid} | {_f(s['net_pnl_liq'])} | {_f(s['gross_pnl'])} | {_f(s['fees_paid'])} | "
                 f"{_f(s['slippage_paid'])} | {_f(s['estimated_closing_costs'])} | {_f(s['unrealised_pnl'])} | "
                 f"{s['max_drawdown_liq_pct']:.2f}% | {s['exposure_avg_pct']:.1f}% | {s['positions_closed']} / "
                 f"{s['positions_open']} |")
    def level(o):
        if o.get("effective_confidence_level") is None:
            return "n/a"
        return f"{o['confidence_level']:.2f} -> {o['effective_confidence_level']:.4f} (k={o['claim_family_size']})"
    L += ["\n## Objective A: P(net outcome over 14 days > 0)\n",
          "| arm | complete windows | positive | share | halt windows | no-trade windows | level (effective) | "
          "lower bound | claim |", "|---|---|---|---|---|---|---|---|---|"]
    for aid, a in results["arms"].items():
        o = a["objective_A"]
        share = "n/a" if o["share_positive"] is None else f"{o['share_positive']:.2f}"
        lb = "n/a" if o.get("lower_bound") is None else f"{o['lower_bound']:.5f}"
        L.append(f"| {aid} | {o['windows_complete']} | {o['positive']} | {share} | {o['halt_windows']} | "
                 f"{o['no_trade_windows']} | {level(o)} | {lb} | {o['claim']} |")
    L += ["\n## Objective B: net weekly return on principal\n",
          "| arm | complete weeks | mean | worst | best | weeks >= 20% | weeks >= 30% | level (effective) | claim |",
          "|---|---|---|---|---|---|---|---|---|"]
    for aid, a in results["arms"].items():
        o = a["objective_B"]
        L.append(f"| {aid} | {o['weeks_complete']} | {_f(o['mean_weekly_return_pct'], 2, True)} | "
                 f"{_f(o['worst_week_pct'], 2, True)} | {_f(o['best_week_pct'], 2, True)} | {o['weeks_ge_20pct']} | "
                 f"{o['weeks_ge_30pct']} | {level(o)} | {o['claim']} |")
    L += ["", "Objectives A and B are separate, each with its own claim family. A claim needs the owner's approved "
              "definition, confidence procedure, claim family and minimum sample, is made at the effective level "
              "for its family, and is taken only at the horizon end; until then every measurement is shown and no "
              "claim is made.", ""]
    ev = results.get("evidence", {})
    L += ["## Data evidence (gaps are recorded, never repaired; valuation policy unchanged)\n",
          "Ledger anomalies by code: " + (", ".join(f"{k} {v}" for k, v in ev.get("ledger_anomalies_by_code",
                                                                              {}).items()) or "none"), ""]
    gaps = ev.get("coins_with_missing_days", {})
    if gaps:
        L += ["| coin | days without a bar | last bar | stale at the end |", "|---|---|---|---|"]
        L += [f"| {s} | {g['count']} | {g['last_bar']} | {'yes' if g['stale_at_end'] else 'no'} |"
              for s, g in sorted(gaps.items())]
    else:
        L.append("Every coin has a bar on every evaluated day.")
    stale = [(aid, a["summary"]["stale_valued_position_days"], a["summary"]["stale_valued_coins"])
             for aid, a in results["arms"].items() if a["summary"]["stale_valued_position_days"]]
    L += ["", "Holdings valued at an earlier close (position-days): " + ("; ".join(
        f"{aid} {n} ({', '.join(c)})" for aid, n, c in stale) or "none")]
    missed = [(aid, m) for aid, a in results["arms"].items() for m in a.get("missed_allocations", [])]
    L += ["Baseline allocations not bought: " + ("; ".join(f"{aid} {m['pair']} {m['share_usdt']:,.2f} USDT ({m['day']})"
                                                          for aid, m in missed) or "none"), ""]
    txt = "\n".join(L) + "\n"
    os.makedirs(os.path.join(store.root, "reports"), exist_ok=True)
    for p in (os.path.join(store.root, "reports", f"{key}.md"), os.path.join(store.root, "REPORT_LATEST.md")):
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(txt)
    return txt


def status(state_dir: Optional[str] = None) -> Dict[str, Any]:
    store = Store(state_dir)
    if not os.path.exists(store.study_path):
        return {"locked": False, "state": store.root,
                "lock_intent": os.path.exists(store.intent_path)}
    study = store.study()
    entries, head, lp = read_chain(store.ledger_path)
    runs, _, rp = read_chain(store.runs_path)
    last = next((r for r in reversed(runs) if r.get("kind") == "run"), None)
    return {"locked": True, "study_id": study["study_id"], "lock_utc": study["lock_utc"],
            "observations_from": study["observations_from"], "horizon_end_day": study["horizon_end_day"],
            "arms": [a["arm_id"] for a in study["arms"]], "ledger_entries": len(entries),
            "ledger_bars": sum(1 for e in entries if e["kind"] == "bar"), "problems": lp + rp,
            "latest_run": last, "label": LABEL}


# ---------------------------------------------------------------------------------------------- command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="forward_enrol", description="I8-lite forward study (research only)")
    ap.add_argument("--state", default=None)
    ap.add_argument("--registry", default=None)
    ap.add_argument("--shadow", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    dr = sub.add_parser("draft")
    dr.add_argument("--out", required=True)
    dr.add_argument("--specialist", action="append", default=[])
    dr.add_argument("--ensemble", action="append", default=None)
    dr.add_argument("--no-frozen", action="store_true")
    dr.add_argument("--horizon-days", type=int, default=DEFAULT_HORIZON_DAYS)
    dr.add_argument("--selection-rule", default=None)
    lk = sub.add_parser("lock")
    lk.add_argument("--draft", required=True)
    lk.add_argument("--decisions", required=True)
    ig = sub.add_parser("ingest")
    ig.add_argument("--run", default=None)
    for name in ("update", "run", "report", "status", "recover", "finalise"):
        sub.add_parser(name)
    ve = sub.add_parser("verify")
    ve.add_argument("--checkpoint", action="append", default=[])
    a = ap.parse_args(argv)
    try:
        if a.cmd == "draft":
            d = build_draft(a.registry or XR.DEFAULT_ROOT, a.shadow or DEFAULT_SHADOW, a.specialist, a.ensemble,
                            not a.no_frozen, a.horizon_days, a.selection_rule)
            out = os.path.abspath(a.out)
            if out.startswith(APP + os.sep) and not out.startswith(os.path.join(APP, "state") + os.sep):
                raise I8Error("write the draft under state/ or outside the app folder")
            try:
                write_once_bytes(out, json_bytes(d))
            except OutputExists:
                raise I8Error(f"{out} exists; a draft is written once") from None
            doc = {"draft": out, "draft_sha256": _sha_file(out), "arms": [x["arm_id"] for x in d["arms"]],
                   "decisions_required": [x["id"] for x in d["decisions_required"]]}
        elif a.cmd == "lock":
            s = lock(a.draft, a.decisions, a.state, a.registry, a.shadow)
            doc = {k: s[k] for k in ("study_id", "lock_utc", "observations_from", "first_decision_day",
                                     "horizon_end_day")}
        elif a.cmd == "ingest":
            doc = ingest(a.state, a.shadow, a.run, registry_root=a.registry)
        elif a.cmd == "update":
            doc = update(a.state, a.registry)
        elif a.cmd == "run":
            doc = {"ingest": ingest(a.state, a.shadow, registry_root=a.registry), "update": update(a.state, a.registry)}
        elif a.cmd == "verify":
            doc = verify(a.state, a.registry, checkpoints=a.checkpoint)
            print(json.dumps(doc, indent=1, default=str))
            return EXIT_OK if doc["ok"] else EXIT_PROBLEMS
        elif a.cmd == "report":
            p = os.path.join(Store(a.state).root, "REPORT_LATEST.md")
            print(open(p, encoding="utf-8").read() if os.path.exists(p) else "no report yet")
            return EXIT_OK
        elif a.cmd == "status":
            doc = status(a.state)
        elif a.cmd == "recover":
            doc = recover(a.state)
        else:
            doc = finalise(a.state, a.registry)
    except (I8Error, XR.RegistryError) as e:
        print(f"REFUSED: {e}")
        return EXIT_REFUSED
    print(json.dumps(doc, indent=1, default=str))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
