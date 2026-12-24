"""Paper-test access preparation (P4): the two-phase plan, its gates and the once-only HOLDOUT. No LLM, no network.

**The only planned route for this study (D-24).** Fresh data from 2027-01-01 UTC (the 120-bar warm-up) and the holdout
from 2027-05-01 UTC, read only through the paper intake (``core.market_intake``). The old RL1 confirmatory route stays
disabled (``core.research_engine.datasets.CONFIRMATORY_START`` is None) and so does the single-phase REAL plan of the
paper wiring (``core.paper_contract.REAL_CONFIRMATORY_ACCESS`` is False); every command here refuses
(``PARALLEL_ROUTE``) if either is ever opened, so no parallel path can exist. Imports are manual and nothing is
scheduled (D-17).

**Production real access is disabled** (``REAL_ACCESS_ENABLED = False`` here and ``REAL_HOLDOUT_SERVING = False`` in
the intake): a REAL plan is refused by every command. Opening it is a separately approved change made **before** the
lock (the lock pins these source files, so a change after the lock refuses with ``METHOD_SOURCE_CHANGED``); from then
on access is governed only by the gates below, checked from state, and the operator's typed approval. FIXTURE plans
(fixture symbols ``ZZ…USDT``, a fixture-labelled calibration) run the identical gates on the real calendar with a
simulated UTC clock, and every output is labelled ineligible.

**Commands** (each writes once; an identical repeat writes nothing; rejections are recorded once):
1. ``lock --plan <folder>`` (before 2027-01-01T00:00Z): the immutable plan (``PAPER_PLAN.json``: candidates with their
   EXPLORATION fingerprints, cluster map, calibration pin, every rule, power, budgets, the bootstrap seed and the
   pack's gate defaults), re-checked against the intake and calibration states. Writes ``locks/<plan sha256>/``: the
   plan, ``lock.json`` (the method-source hashes, costs, intake policy, journal head and calibration) and
   ``ANCHOR.txt`` for the external anchor. One plan per access state.
2. ``register --plan <sha> --anchor-sha256 <typed>`` (from 2027-05-01): checks the typed anchor, the method sources,
   every pinned input and the warm-up (complete, or each missing day past its 7-day wait; no ``VOID_DATA``), pins
   the WARMUP fingerprints, computes the screen from the warm-up bars only, requires at least 9 eligible pairs and
   fixes both arms. Refused if the holdout was already opened (for any plan).
3. ``approve --approval <folder>``: records the operator's typed approval (``ACCESS_APPROVAL.json``), which names the
   plan, registration and anchor hashes and repeats the exact approval statement.
4. ``evaluate --plan <sha> --anchor-sha256 <typed>`` (once the last holdout day is due): re-checks G1-G7, applies the
   ``VOID_DATA`` rule to the holdout from the intake's ledger (before any holdout bar is read), then opens the holdout
   once in the intake, reads it under that access record, simulates both arms with per-pair costs and writes the
   single evaluation: the primary paired test, the secondary tests against buy and hold with the cumulative
   population DSR >= 0.95, and the independent-positions diagnostic.
5. ``status``: read-only.

**Gates** (``GATES``): G1 lock and anchor; G2 date and warm-up eligibility; G3 at least 9 screened pairs; G4 no
``VOID_DATA``; G5 method sources unchanged; G6 once-only holdout; G7 typed approval.

**VOID_DATA** (pack default): once a day is due (7 days after its bar closes), if at least 50% of the active pairs
miss that same day the warm-up (at registration) or the evaluation is void: nothing is run through forced exits, and
a new plan would need a new approval. A pair that misses a day ends there (the intake never fills gaps) and stops
being active.

Exit codes: 0 done or already done; 2 rejected; 15 refused (state integrity, changed method source, a holdout already
used, a parallel route, unsafe folder, lock busy, usage).
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from core import market_intake as MI
from core import paper_contract as PC
from core import paper_wire as PW
from core import universe_comparison as U
from core.research_engine import datasets as RD
from core.research_engine.jobs import StoreBusy, held_lock, iso, parse_iso, sha256_bytes, utcnow

APP_ROOT = MI.APP_ROOT
PLAN_SCHEMA = "of2.paper_plan_two_phase.v1"
PLAN_NAME = PC.PLAN_NAME
LOCK_SCHEMA = "of2.paper_lock.v1"
REGISTRATION_SCHEMA = "of2.paper_registration_two_phase.v1"
EVALUATION_SCHEMA = "of2.paper_evaluation_two_phase.v1"
APPROVAL_SCHEMA = "of2.holdout_access_approval.v1"
APPROVAL_NAME = "ACCESS_APPROVAL.json"
APPROVAL_STATEMENT = "I approve opening the HOLDOUT once, for this registered plan only, after gates G1-G7 hold."
ANCHOR_NAME = "ANCHOR.txt"
FIXTURE, REAL = PC.FIXTURE, PC.REAL
REAL_ACCESS_ENABLED = False
SOURCES = PW.SOURCES + ("core/paper_access.py", "core/stats/dsr.py")
GATE_DEFAULTS: Dict[str, Any] = {
    "min_screen_pairs": 9,
    "holdout_cap_bars": 365,
    "void_data": {"missing_share": 0.5, "wait_days": MI.MISSING_WAIT_DAYS},
    "dsr": {"bar": 0.95, "population": "every arm registered in this access state (cumulative)"},
    "independent_positions": {k: U.CONFIG["exposure"][k] for k in ("corr_lookback_bars", "corr_min_rows")},
}
GATES = {
    "G1": "the plan is locked (before 2027-01-01) and the typed anchor equals the lock's ANCHOR.txt SHA-256",
    "G2": "on or after 2027-05-01; the warm-up 2027-01-01..2027-04-30 imported (bars only accepted once closed) and "
          "every missing day past its 7-day wait; the holdout's last day due before the evaluation",
    "G3": "at least 9 pairs pass the warm-up screen",
    "G4": "no VOID_DATA day: under 50% of the active pairs miss any one due day (warm-up and holdout)",
    "G5": "the method source hashes equal the locked ones",
    "G6": "the holdout has not been opened for any other plan (once-only, recorded in the intake)",
    "G7": "the operator's typed approval record names this registration and anchor",
}
LABEL = ("FIXTURE ACCESS-PREP ONLY: fixture symbols, fixture-labelled costs and a simulated clock. Ineligible for any "
         "profitability or performance claim, for confirmatory evidence and for promotion.")
FLAGS_FALSE = PC.FLAGS_FALSE
LABELS = {"FIXTURE_NO_DIFFERENCE": "NO_DIFFERENCE", "FIXTURE_DIFFERENCE_BROAD_AHEAD": "BROAD_BETTER",
          "FIXTURE_DIFFERENCE_NARROW_AHEAD": "NARROW_BETTER"}
EXIT_OK, EXIT_REJECTED, EXIT_REFUSED = PC.EXIT_OK, PC.EXIT_REJECTED, PC.EXIT_REFUSED
_p, _sorted, Refusal = PC._p, PC._sorted, PC.Refusal


def default_state_dir() -> str:
    return os.path.join(os.environ.get("OF2_STATE_DIR") or os.path.join(APP_ROOT, "state"), "paper_access")


def check_single_route() -> None:
    """D-24: the paper intake is the only route. Refuse if the RL1 confirmatory role or the single-phase REAL paper
    plan were ever opened."""
    if RD.CONFIRMATORY_START is not None or "CONFIRMATORY" in RD.ENABLED_ROLES:
        raise Refusal("PARALLEL_ROUTE", "the RL1 confirmatory route is open; the paper intake must be the only route")
    if PC.REAL_CONFIRMATORY_ACCESS:
        raise Refusal("PARALLEL_ROUTE", "the single-phase REAL paper plan is open; the two-phase plan must be the only "
                      "REAL route")


def _strings(obj) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


# ===================================================================================== the plan
def check_plan(plan: Any, now: datetime) -> List[Dict[str, str]]:
    f = PLAN_NAME
    keys = {"schema", "mode", "prepared_by", "expires_at", "protocol", "candidates", "calibration", "config", "costs",
            "power", "budgets", "gates"}
    if not isinstance(plan, dict) or set(plan) != keys:
        return [_p("PLAN_SCHEMA", f"the plan must have exactly the keys {sorted(keys)} (an incomplete plan is "
                   "refused)", f)]
    P: List[Dict[str, str]] = []
    if plan["schema"] != PLAN_SCHEMA:
        P.append(_p("PLAN_SCHEMA", f"schema must be {PLAN_SCHEMA!r}", f))
    mode = plan["mode"]
    if mode not in (FIXTURE, REAL):
        P.append(_p("PLAN_SCHEMA", "mode must be FIXTURE or REAL", f))
    if mode == REAL and not REAL_ACCESS_ENABLED:
        P.append(_p("REAL_ACCESS_DISABLED", "production real access is disabled in this code version; open gates: "
                    + "; ".join(PC.REAL_ACCESS_GATES), f))
    if not isinstance(plan["prepared_by"], str) or not plan["prepared_by"].strip():
        P.append(_p("PLAN_SCHEMA", "prepared_by must be named", f))
    if any("PENDING" in s.upper() for s in _strings(plan)):
        P.append(_p("PENDING_VALUE", "every control must be set: the plan still holds a PENDING value (L4)", f))
    exp = parse_iso(plan["expires_at"]) if isinstance(plan["expires_at"], str) else None
    if exp is None:
        P.append(_p("PLAN_SCHEMA", "expires_at must be an ISO time with a time zone", f))
    elif now >= exp:
        P.append(_p("PLAN_EXPIRED", f"the plan expired at {plan['expires_at']}; a new plan needs a new approval", f))

    pr = plan["protocol"]
    cap = GATE_DEFAULTS["holdout_cap_bars"]
    if not isinstance(pr, dict) or set(pr) != {"warmup_first", "warmup_bars", "holdout_first", "holdout_bars"}:
        P.append(_p("PLAN_SCHEMA", "protocol must be exactly warmup_first, warmup_bars, holdout_first, holdout_bars",
                    f))
    elif {k: pr[k] for k in PC.APPROVED} != PC.APPROVED:
        P.append(_p("PROTOCOL_MISMATCH", f"the protocol must be the approved {PC.APPROVED}", f))
    elif not PC._int(pr["holdout_bars"]) or pr["holdout_bars"] > cap:
        P.append(_p("PLAN_SCHEMA", f"holdout_bars must be a positive integer of at most the {cap}-bar cap", f))
    elif exp is not None and exp <= MI.due_from(PC.holdout_last(plan)):
        P.append(_p("PLAN_SCHEMA", f"expires_at must be after the evaluation is due "
                    f"({iso(MI.due_from(PC.holdout_last(plan)))})", f))

    c = plan["candidates"]
    if not isinstance(c, dict) or set(c) != {"symbols", "clusters", "narrow", "broad"}:
        P.append(_p("PLAN_SCHEMA", "candidates must be exactly symbols, clusters, narrow, broad", f))
    else:
        syms = c["symbols"]
        if not isinstance(syms, dict) or not syms or not all(isinstance(k, str) and MI.SYMBOL_RE.fullmatch(k)
                                                             and isinstance(v, str) and MI.HEX64_RE.fullmatch(v)
                                                             for k, v in syms.items()):
            P.append(_p("PLAN_SCHEMA", "candidates.symbols must map USDT pairs to their EXPLORATION fingerprints", f))
        else:
            fixture = [s.startswith(MI.FIXTURE_SYMBOL_PREFIX) for s in syms]
            if mode == FIXTURE and not all(fixture):
                P.append(_p("PLAN_SCHEMA", "FIXTURE plans use only fixture (ZZ…) symbols", f))
            if mode == REAL and any(fixture):
                P.append(_p("PLAN_SCHEMA", "REAL plans may not use fixture (ZZ…) symbols", f))
            cl = c["clusters"]
            if not isinstance(cl, dict) or set(cl) != set(syms) or not all(PC._int(v, 0) for v in cl.values()):
                P.append(_p("PLAN_SCHEMA", "candidates.clusters must give a non-negative integer for every symbol",
                            f))
        try:
            U.check_sizes(c["narrow"], c["broad"])
        except U.PlanInvalid as e:
            P.append(_p("PLAN_SCHEMA", f"arm sizes: {e}", f))

    cal = plan["calibration"]
    if not isinstance(cal, dict) or set(cal) != {"plan_sha256", "calibration_sha256"} or not all(
            isinstance(v, str) and MI.HEX64_RE.fullmatch(v) for v in cal.values()):
        P.append(_p("PLAN_SCHEMA", "calibration must pin plan_sha256 and calibration_sha256", f))

    cfg = plan["config"]
    if not isinstance(cfg, dict) or set(cfg) != {"signal", "screen", "risk", "test"}:
        P.append(_p("PLAN_SCHEMA", "config must be exactly signal, screen, risk, test", f))
    else:
        if cfg["signal"] != PC.SIGNAL:
            P.append(_p("PLAN_SCHEMA", f"signal must be {PC.SIGNAL}", f))
        sc, rk, te = cfg["screen"], cfg["risk"], cfg["test"]
        if not isinstance(sc, dict) or set(sc) != PC.SCREEN_KEYS or not (
                PC._int(sc["volume_lookback_bars"]) and PC._int(sc["min_listing_age_bars"])
                and PC._num(sc["min_median_quote_volume"], False) and isinstance(sc["excluded_symbols"], list)):
            P.append(_p("PLAN_SCHEMA", f"screen must be exactly {sorted(PC.SCREEN_KEYS)}", f))
        elif max(sc["volume_lookback_bars"], sc["min_listing_age_bars"]) > MI.WARMUP_BARS:
            P.append(_p("HOLDOUT_LEAKAGE", "screen lookbacks must fit inside the 120-bar warm-up", f))
        if not isinstance(rk, dict) or set(rk) != PC.RISK_KEYS or not all(PC._num(rk[k]) for k in PC.RISK_KEYS) \
                or not (PC._int(rk["beta_lookback_bars"]) and PC._int(rk["beta_min_obs"])):
            P.append(_p("PLAN_SCHEMA", f"risk must be exactly {sorted(PC.RISK_KEYS)}, all positive", f))
        elif rk["beta_lookback_bars"] > MI.WARMUP_BARS:
            P.append(_p("HOLDOUT_LEAKAGE", "the beta lookback must fit inside the 120-bar warm-up", f))
        if not isinstance(te, dict) or set(te) != {"bootstrap", "holm_alpha", "family"} or te["family"] != PC.FAMILY \
                or not isinstance(te["holm_alpha"], float) or not 0 < te["holm_alpha"] < 1 \
                or not isinstance(te["bootstrap"], dict) or set(te["bootstrap"]) != {"block_bars", "n_boot", "seed"} \
                or not all(PC._int(v, 0) for v in te["bootstrap"].values()):
            P.append(_p("PLAN_SCHEMA", f"test must be bootstrap {{block_bars, n_boot, seed}}, a float holm_alpha and "
                        f"family {PC.FAMILY}", f))
    co = plan["costs"]
    if not isinstance(co, dict) or set(co) != {"delist_exit_multiplier", "stress_multiplier"} or not all(
            PC._num(v) and v >= 1 for v in co.values()):
        P.append(_p("PLAN_SCHEMA", "costs must be exactly delist_exit_multiplier and stress_multiplier, both >= 1 "
                    "(per-pair costs come from the pinned calibration)", f))
    if not isinstance(plan["power"], dict):
        P.append(_p("PLAN_SCHEMA", "power must be the explicit power parameters", f))
    bu = plan["budgets"]
    if not isinstance(bu, dict) or set(bu) != {"max_symbols", "max_cells", "max_seconds"} or not (
            PC._int(bu["max_symbols"]) and PC._int(bu["max_cells"]) and PC._num(bu["max_seconds"])):
        P.append(_p("PLAN_SCHEMA", "budgets must be exactly positive max_symbols, max_cells and max_seconds", f))
    elif isinstance(c, dict) and isinstance(c.get("symbols"), dict) and len(c["symbols"]) > bu["max_symbols"]:
        P.append(_p("BUDGET_EXCEEDED", f"{len(c['symbols'])} symbols > max_symbols {bu['max_symbols']}", f))
    if plan["gates"] != GATE_DEFAULTS:
        P.append(_p("GATES_NOT_DEFAULT", f"gates must be the decision pack's defaults {GATE_DEFAULTS}", f))
    return _sorted(P)


def view(plan: Dict[str, Any], symbols) -> Dict[str, Any]:
    """The plan in the paper wiring's shape over ``symbols``, for the reused contract and evaluator helpers."""
    c = plan["candidates"]
    syms = symbols if isinstance(symbols, dict) else {s: c["symbols"].get(s) for s in symbols}
    return {**plan, "universe": {"symbols": syms, "clusters": {s: c["clusters"][s] for s in syms},
                                 "narrow": c["narrow"], "broad": c["broad"]}}


def missing_days(iled: Dict[str, Any], role: str, symbols, first: date, last: date) -> Dict[str, Optional[date]]:
    """Per pair, the first day in ``first .. last`` without a bar (None when complete). The intake never fills or
    bridges a gap, so a missing day ends the pair's series."""
    out: Dict[str, Optional[date]] = {}
    for s in sorted(symbols):
        ser = iled["series"].get((role, s))
        if ser is None or date.fromisoformat(ser["first"]) > first:
            out[s] = first
        elif date.fromisoformat(ser["last"]) < last:
            out[s] = date.fromisoformat(ser["last"]) + timedelta(days=1)
        else:
            out[s] = None
    return out


def void_data(missing: Dict[str, Optional[date]], now: datetime) -> Tuple[List[str], List[Dict[str, Any]]]:
    """(pairs whose missing day is not yet due, VOID_DATA days). A day is void when at least the pack's share of the
    pairs still active that day miss it, once the day is due."""
    pending = sorted(s for s, d in missing.items() if d is not None and now < MI.due_from(d))
    by_day: Dict[date, List[str]] = {}
    for s, d in missing.items():
        if d is not None:
            by_day.setdefault(d, []).append(s)
    active, void = len(missing), []
    for d in sorted(by_day):
        k = len(by_day[d])
        if now >= MI.due_from(d) and active and k / active >= GATE_DEFAULTS["void_data"]["missing_share"]:
            void.append({"date": d.isoformat(), "missing": k, "active": active, "symbols": sorted(by_day[d])})
        active -= k
    return pending, void


def anchor_text(lock: Dict[str, Any], lock_sha: str) -> bytes:
    i = lock["intake"]
    lines = ["OF2 paper-test preregistration anchor (of2.anchor.v1)", f"mode: {lock['mode']}",
             f"plan_sha256: {lock['plan_sha256']}", f"lock_sha256: {lock_sha}", f"locked_at: {lock['locked_at']}",
             f"calibration_plan_sha256: {lock['calibration']['plan_sha256']}",
             f"calibration_record_sha256: {lock['calibration']['calibration_sha256']}",
             f"intake_policy_sha256: {i['policy_sha256']}", f"intake_journal_sha256: {i['journal_sha256']}",
             f"intake_calibration_sha256: {i['calibration_sha256']}",
             *[f"source {k}: {v}" for k, v in sorted(lock["source_sha256"].items())],
             f"holdout: {lock['protocol']['holdout_first']}..{lock['protocol']['holdout_last']}",
             f"evaluation_due: {lock['protocol']['evaluation_due']}", f"label: {lock['label']}"]
    return ("\n".join(lines) + "\n").encode("utf-8")


# ===================================================================================== state
class AccessState(PC.PaperState):
    """Append-only, hash-chained journal (RL0's scheme) with write-once files; every file is re-hashed on replay."""

    def __init__(self, state_dir: Optional[str] = None):
        self.dir = MI._check_state_dir(state_dir or default_state_dir())
        self.journal_path = os.path.join(self.dir, "journal.jsonl")
        self.lock_path = os.path.join(self.dir, "access.lock")

    def sub(self, kind: str, sha: str) -> str:
        return os.path.join(self.dir, kind, sha)

    def _read(self, kind, sha, name, want=None) -> bytes:
        raw = MI._read_regular(os.path.join(self.sub(kind, sha), name), MI.MAX_MANIFEST_BYTES)
        if want is not None and sha256_bytes(raw) != want:
            raise ValueError(f"{kind}/{name} hash")
        return raw

    def ledger(self) -> Dict[str, Any]:
        locks, regs, approvals, evals, rejections = {}, {}, {}, {}, 0
        for n, e in enumerate(self.journal(), 1):
            kind = e.get("event")
            try:
                psha = e.get("plan_sha256")
                if kind == "LOCKED":
                    plan = json.loads(self._read("locks", psha, PLAN_NAME, psha).decode("utf-8"))
                    lock = json.loads(self._read("locks", psha, "lock.json", e["lock_sha256"]).decode("utf-8"))
                    anchor = self._read("locks", psha, ANCHOR_NAME, e["anchor_sha256"])
                    if anchor != anchor_text(lock, e["lock_sha256"]) or lock["plan_sha256"] != psha:
                        raise ValueError("the anchor does not derive from the lock")
                    locks[psha] = {"plan": plan, "lock": lock, "lock_sha256": e["lock_sha256"],
                                   "anchor_sha256": e["anchor_sha256"]}
                elif kind == "REGISTERED":
                    if psha not in locks:
                        raise ValueError("registered without a lock")
                    raw = self._read("registrations", psha, "registration.json", e["registration_sha256"])
                    regs[psha] = {"record": json.loads(raw.decode("utf-8")), "sha256": e["registration_sha256"]}
                elif kind == "APPROVED":
                    if psha not in regs:
                        raise ValueError("approved without a registration")
                    raw = self._read("approvals", psha, APPROVAL_NAME, e["approval_sha256"])
                    approvals[psha] = {"record": json.loads(raw.decode("utf-8")), "sha256": e["approval_sha256"]}
                elif kind == "EVALUATED":
                    if psha not in regs:
                        raise ValueError("evaluated without a registration")
                    files = {name: json.loads(self._read("evaluations", psha, name, sha).decode("utf-8"))
                             for name, sha in e["files"].items()}
                    evals[psha] = {"files": files, "status": e["status"]}
                elif kind == "REJECTED":
                    p = os.path.join(self.dir, "rejections", e["rejection_sha256"] + ".json")
                    if sha256_bytes(MI._read_regular(p, MI.MAX_CALIBRATION_BYTES)) != e["rejection_sha256"]:
                        raise ValueError("rejection record")
                    rejections += 1
                else:
                    raise ValueError(f"unknown event {kind!r}")
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as ex:
                raise Refusal("STATE_INTEGRITY", f"journal line {n} ({kind}) failed its check ({ex})")
        return {"locks": locks, "registrations": regs, "approvals": approvals, "evaluations": evals,
                "rejections": rejections}

    def reject(self, command, input_sha, problems, now) -> Dict[str, Any]:
        data = MI._json_bytes({"schema": "of2.paper_access_state.v1", "kind": f"{command}_rejection",
                               "input_sha256": input_sha, "problems": problems})
        rsha = sha256_bytes(data)
        path = os.path.join(self.dir, "rejections", rsha + ".json")
        new = not os.path.lexists(path)
        if new:
            self._put(path, data)
            self._append("REJECTED", now, command=command, rejection_sha256=rsha, input_sha256=input_sha,
                         codes=sorted({p["code"] for p in problems}))
        return {"status": "REJECTED", "exit_code": EXIT_REJECTED, "rejection_sha256": rsha,
                "rejection_recorded": "new" if new else "identical rejection already recorded",
                "input_sha256": input_sha, "problems": problems}


# ===================================================================================== shared checks
def _cal_problems(plan, costs, iled) -> List[Dict[str, str]]:
    """L3: the intake holds a pinned calibration (for REAL, the plan's own record); the calibration's label matches
    the plan's mode."""
    P = []
    pinned = iled["calibration"]
    if pinned is None:
        P.append(_p("CALIBRATION_NOT_PINNED", "the intake has no pinned calibration (L3)"))
    elif plan["mode"] == REAL and pinned["sha256"] != plan["calibration"]["calibration_sha256"]:
        P.append(_p("INPUT_MISMATCH", "the intake's pinned calibration is not the plan's calibration record"))
    st = set(costs.get("status", {}).values())
    if plan["mode"] == REAL and st != {"CALIBRATED"}:
        P.append(_p("NOT_ELIGIBLE", "a REAL plan needs a CALIBRATED calibration"))
    if plan["mode"] == FIXTURE and "CALIBRATED" in st:
        P.append(_p("PLAN_SCHEMA", "a FIXTURE plan must use a fixture-labelled calibration"))
    return P


def _gate_problems(led, psha, anchor_sha256, now) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """G1 and G5 for a locked plan, plus the plan's own checks at ``now`` (expiry, REAL disabled)."""
    lk = led["locks"][psha]
    if PC.source_hashes(SOURCES) != lk["lock"]["source_sha256"]:
        raise Refusal("METHOD_SOURCE_CHANGED", "the method source files differ from the locked ones (G5)")
    P = check_plan(lk["plan"], now)
    if not (isinstance(anchor_sha256, str) and anchor_sha256 == lk["anchor_sha256"]):
        P.append(_p("ANCHOR_MISMATCH", "the typed anchor SHA-256 is not the lock's ANCHOR.txt SHA-256 (G1)"))
    return lk, P


def _inputs(plan, lk, intake_state, calibration_state, iled) -> List[Dict[str, str]]:
    """L2/L3 again: the EXPLORATION fingerprints, the calibration pin and its costs, and the intake's calibration."""
    P, costs = PC.check_inputs(view(plan, plan["candidates"]["symbols"]), intake_state, calibration_state)
    if not P and costs != lk["lock"]["costs"]:
        P.append(_p("INPUT_MISMATCH", "the per-pair costs differ from the lock"))
    for s, fp in sorted(plan["candidates"]["symbols"].items()):
        got = iled["series"].get((MI.EXPLORATION, s))
        if got is None or got["fingerprint"] != fp:
            P.append(_p("INPUT_MISMATCH", f"{s}: the EXPLORATION series changed since the lock", s))
    cal = iled["calibration"]
    if (cal["sha256"] if cal else None) != lk["lock"]["intake"]["calibration_sha256"]:
        P.append(_p("INPUT_MISMATCH", "the intake's pinned calibration differs from the lock"))
    return P


def _warm_rows(reader, plan, symbols) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Optional[str]]]:
    rows, fps = {}, {}
    for s in sorted(symbols):
        if (MI.WARMUP, s) in reader.ledger["series"]:
            got = reader.read_series(MI.WARMUP, s)
            rows[s], fps[s] = RD.csv_to_rows(got["csv"]), got["fingerprint"]
        else:
            rows[s], fps[s] = [], None
    return rows, fps


def _screen(plan, rows) -> Dict[str, Any]:
    panel = PW.build_panel(view(plan, sorted(rows)), rows, MI.WARMUP_LAST)
    return U.screen(panel.upto(MI.WARMUP_BARS), plan["config"])


def _dates(missing):
    return {s: (d.isoformat() if d else None) for s, d in missing.items()}


# ===================================================================================== commands
def lock(plan_folder: str, intake_state: str, calibration_state: str, state_dir: Optional[str] = None,
         now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or utcnow()
    check_single_route()
    st = AccessState(state_dir)
    with held_lock(st.lock_path):
        led = st.ledger()
        raw, plan, P = PC.read_plan_folder(plan_folder)
        psha = sha256_bytes(raw) if raw is not None else None
        base = {"command": "lock", "now": iso(now)}
        if psha in led["locks"]:
            lk = led["locks"][psha]
            return {**base, "status": "ALREADY_LOCKED", "exit_code": EXIT_OK, "plan_sha256": psha,
                    "anchor_sha256": lk["anchor_sha256"], "problems": []}
        if plan is not None:
            P += check_plan(plan, now)
        if led["locks"]:
            P.append(_p("PLAN_ALREADY_LOCKED", "a plan is already locked in this access state; one preregistration "
                        "per holdout (a new plan needs a new approval and a new state)"))
        if now >= MI.FRESH_FROM_DT:
            P.append(_p("LOCK_TOO_LATE", "the plan must be locked before fresh data starts (2027-01-01T00:00Z)"))
        mh = None
        if not P:
            try:
                mh = U.planned_min_holdout(plan["power"])
            except U.PlanInvalid as e:
                P.append(_p("PLAN_SCHEMA", f"power parameters: {e}"))
            else:
                if mh["min_holdout_bars"] > GATE_DEFAULTS["holdout_cap_bars"]:
                    P.append(_p("NO_GO_UNDERPOWERED", f"the planned minimum holdout {mh['min_holdout_bars']} bars "
                                f"exceeds the {GATE_DEFAULTS['holdout_cap_bars']}-bar cap: NO-GO for a confirmatory "
                                "test (L5)"))
                elif plan["protocol"]["holdout_bars"] < mh["min_holdout_bars"]:
                    P.append(_p("UNDERPOWERED", f"holdout_bars {plan['protocol']['holdout_bars']} < the planned "
                                f"minimum {mh['min_holdout_bars']}"))
        costs: Dict[str, Any] = {}
        istate = MI.IntakeState(intake_state)
        iled = None
        if not P:
            P, costs = PC.check_inputs(view(plan, plan["candidates"]["symbols"]), intake_state, calibration_state)
        if not P:
            iled = istate.ledger()
            P += _cal_problems(plan, costs, iled)
            if any(r["role"] in MI.FRESH_ROLES for r in iled["batches"].values()):
                P.append(_p("LOCK_TOO_LATE", "fresh data was already accepted by the intake"))
            cells = len(plan["candidates"]["symbols"]) * (MI.WARMUP_BARS + plan["protocol"]["holdout_bars"])
            if cells > plan["budgets"]["max_cells"]:
                P.append(_p("BUDGET_EXCEEDED", f"{cells} panel cells > max_cells {plan['budgets']['max_cells']}"))
        if P:
            return {**base, **st.reject("lock", psha, _sorted(P), now)}
        last = PC.holdout_last(plan)
        lock_rec = {"schema": LOCK_SCHEMA, "plan_sha256": psha, "mode": plan["mode"], "locked_at": iso(now),
                    "source_sha256": PC.source_hashes(SOURCES), "costs": costs, "calibration": plan["calibration"],
                    "exploration_fingerprints": dict(sorted(plan["candidates"]["symbols"].items())),
                    "intake": {"policy_sha256": MI.policy_sha256(), "journal_sha256": istate._marks()[0],
                               "calibration_sha256": iled["calibration"]["sha256"]},
                    "power": mh, "gates": GATE_DEFAULTS, "gate_text": GATES,
                    "protocol": {**plan["protocol"], "holdout_last": last.isoformat(),
                                 "evaluation_due": iso(MI.due_from(last))},
                    "real_access_enabled": REAL_ACCESS_ENABLED, "label": LABEL if plan["mode"] == FIXTURE else
                    "REAL preregistration lock", **{k: False for k in FLAGS_FALSE}}
        lb = MI._json_bytes(lock_rec)
        lsha = sha256_bytes(lb)
        anchor = anchor_text(lock_rec, lsha)
        d = st.sub("locks", psha)
        st._put(os.path.join(d, PLAN_NAME), raw)
        st._put(os.path.join(d, "lock.json"), lb)
        st._put(os.path.join(d, ANCHOR_NAME), anchor)
        asha = sha256_bytes(anchor)
        st._append("LOCKED", now, plan_sha256=psha, lock_sha256=lsha, anchor_sha256=asha, mode=plan["mode"])
        return {**base, "status": "LOCKED", "exit_code": EXIT_OK, "plan_sha256": psha, "lock_sha256": lsha,
                "anchor_sha256": asha, "anchor_path": os.path.join(d, ANCHOR_NAME),
                "min_holdout_bars": mh["min_holdout_bars"], "problems": []}


def register(plan_sha: str, anchor_sha256: str, intake_state: str, calibration_state: str,
             state_dir: Optional[str] = None, now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or utcnow()
    check_single_route()
    st = AccessState(state_dir)
    with held_lock(st.lock_path):
        led = st.ledger()
        base = {"command": "register", "plan_sha256": plan_sha, "now": iso(now)}
        if plan_sha in led["registrations"]:
            return {**base, "status": "ALREADY_REGISTERED", "exit_code": EXIT_OK, "problems": []}
        if plan_sha not in led["locks"]:
            return {**base, **st.reject("register", plan_sha, [_p("NOT_LOCKED", "no locked plan has this SHA-256")],
                                        now)}
        lk, P = _gate_problems(led, plan_sha, anchor_sha256, now)
        plan = lk["plan"]
        if now < MI.HOLDOUT_FROM_DT:
            P.append(_p("NOT_YET_ELIGIBLE", "registration is possible only from 2027-05-01T00:00Z, after the warm-up "
                        "(G2)"))
        if led["registrations"]:
            P.append(_p("PLAN_ALREADY_REGISTERED", "another plan is registered in this access state (G6)"))
        cands = plan["candidates"]["symbols"]
        reader = scr = arms = None
        missing: Dict[str, Optional[date]] = {}
        if not P:
            reader = MI.IntakeState(intake_state).reader()
            iled = reader.ledger
            P += _inputs(plan, lk, intake_state, calibration_state, iled)
            if iled["holdout_access"] is not None:
                P.append(_p("HOLDOUT_REUSED", "the intake's holdout was already opened (G6)"))
        if not P:
            missing = missing_days(iled, MI.WARMUP, cands, MI.FRESH_FIRST, MI.WARMUP_LAST)
            pending, void = void_data(missing, now)
            if pending:
                P.append(_p("NOT_YET_DUE", f"warm-up data for {', '.join(pending)} may still arrive (the 7-day wait "
                            "has not passed); register later (G2)"))
            elif void:
                P.append(_p("VOID_DATA", f"market-wide missing warm-up day(s) {[v['date'] for v in void]}: at least "
                            "50% of the active pairs miss the same day (G4); a new plan needs a new approval"))
        if not P:
            rows, wfps = _warm_rows(reader, plan, cands)
            reader.confirm()
            scr = _screen(plan, rows)
            if len(scr["ranking"]) < GATE_DEFAULTS["min_screen_pairs"]:
                P.append(_p("INSUFFICIENT_PAIRS", f"{len(scr['ranking'])} pairs pass the warm-up screen; at least "
                            f"{GATE_DEFAULTS['min_screen_pairs']} are required (G3)"))
            else:
                try:
                    arms = U.choose_arms(scr, plan["candidates"]["narrow"], plan["candidates"]["broad"])
                except U.PlanInvalid as e:
                    P.append(_p("INSUFFICIENT_PAIRS", str(e)))
        if P:
            return {**base, **st.reject("register", plan_sha, _sorted(P), now)}
        reg = {"schema": REGISTRATION_SCHEMA, "plan_sha256": plan_sha, "mode": plan["mode"],
               "lock_sha256": lk["lock_sha256"], "anchor_sha256": lk["anchor_sha256"], "registered_at": iso(now),
               "warmup": {"fingerprints": wfps, "missing_days": _dates(missing), "void_data": []},
               "screen": scr, "arms": arms, "trial_ids": {a: f"{plan_sha}:{a}" for a in U.ARMS},
               "evaluation": {"holdout_first": plan["protocol"]["holdout_first"],
                              "holdout_last": lk["lock"]["protocol"]["holdout_last"],
                              "due": lk["lock"]["protocol"]["evaluation_due"]},
               "gates_passed": ["G1", "G2", "G3", "G4", "G5", "G6"], "approval_statement": APPROVAL_STATEMENT,
               "label": lk["lock"]["label"], **{k: False for k in FLAGS_FALSE}}
        rb = MI._json_bytes(reg)
        st._put(os.path.join(st.sub("registrations", plan_sha), "registration.json"), rb)
        rsha = sha256_bytes(rb)
        st._append("REGISTERED", now, plan_sha256=plan_sha, registration_sha256=rsha)
        return {**base, "status": "REGISTERED", "exit_code": EXIT_OK, "registration_sha256": rsha, "arms": arms,
                "problems": []}


def approve(approval_folder: str, state_dir: Optional[str] = None, now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or utcnow()
    check_single_route()
    st = AccessState(state_dir)
    with held_lock(st.lock_path):
        led = st.ledger()
        base = {"command": "approve", "now": iso(now)}
        folder = os.path.abspath(approval_folder)
        raw, rec, P = None, None, []
        if MI._is_link(folder) or not os.path.isdir(folder):
            P.append(_p("UNSAFE_PATH", "the approval folder must be a real folder"))
        else:
            P += [x for x in MI._scan_bundle(folder, {APPROVAL_NAME}) if x["code"] != "MISSING_FILE"]
            try:
                raw = MI._read_regular(os.path.join(folder, APPROVAL_NAME), MI.MAX_CALIBRATION_BYTES)
                rec = MI._strict_json(raw)
            except (OSError, ValueError, UnicodeDecodeError) as e:
                P.append(_p("APPROVAL_SCHEMA", f"{APPROVAL_NAME} unreadable or not strict JSON ({e})"))
        asha = sha256_bytes(raw) if raw is not None else None
        if asha is not None and any(a["sha256"] == asha for a in led["approvals"].values()):
            return {**base, "status": "ALREADY_APPROVED", "exit_code": EXIT_OK, "approval_sha256": asha,
                    "problems": []}
        keys = {"schema", "plan_sha256", "registration_sha256", "anchor_sha256", "approved_by", "approved_at",
                "statement"}
        if rec is not None and (not isinstance(rec, dict) or set(rec) != keys):
            P.append(_p("APPROVAL_SCHEMA", f"the approval must have exactly the keys {sorted(keys)}"))
        elif rec is not None:
            psha = rec["plan_sha256"]
            reg = led["registrations"].get(psha) if isinstance(psha, str) else None
            at = parse_iso(rec["approved_at"]) if isinstance(rec["approved_at"], str) else None
            if rec["schema"] != APPROVAL_SCHEMA:
                P.append(_p("APPROVAL_SCHEMA", f"schema must be {APPROVAL_SCHEMA!r}"))
            if rec["statement"] != APPROVAL_STATEMENT:
                P.append(_p("APPROVAL_STATEMENT", f"the statement must be typed exactly: {APPROVAL_STATEMENT!r}"))
            if not isinstance(rec["approved_by"], str) or not rec["approved_by"].strip():
                P.append(_p("APPROVAL_SCHEMA", "approved_by must be named"))
            if reg is None:
                P.append(_p("NOT_REGISTERED", "the approval names no registered plan"))
            else:
                lk = led["locks"][psha]
                if lk["plan"]["mode"] == REAL and not REAL_ACCESS_ENABLED:
                    P.append(_p("REAL_ACCESS_DISABLED", "production real access is disabled in this code version"))
                if rec["registration_sha256"] != reg["sha256"]:
                    P.append(_p("APPROVAL_MISMATCH", "the approval names another registration"))
                if rec["anchor_sha256"] != lk["anchor_sha256"]:
                    P.append(_p("ANCHOR_MISMATCH", "the approval names another anchor"))
                if psha in led["approvals"]:
                    P.append(_p("APPROVAL_EXISTS", "this plan already has a different approval; it is never "
                                "replaced"))
                if psha in led["evaluations"]:
                    P.append(_p("ALREADY_EVALUATED", "the plan was already evaluated"))
                if at is None:
                    P.append(_p("APPROVAL_SCHEMA", "approved_at must be an ISO time with a time zone"))
                elif not parse_iso(reg["record"]["registered_at"]) <= at <= now:
                    P.append(_p("APPROVAL_TIME", "approved_at must lie between the registration and now"))
        if P:
            return {**base, **st.reject("approve", asha, _sorted(P), now)}
        st._put(os.path.join(st.sub("approvals", rec["plan_sha256"]), APPROVAL_NAME), raw)
        st._append("APPROVED", now, plan_sha256=rec["plan_sha256"], approval_sha256=asha)
        return {**base, "status": "APPROVED", "exit_code": EXIT_OK, "plan_sha256": rec["plan_sha256"],
                "approval_sha256": asha, "problems": []}


def _effective(panel: U.Panel, held: List[List[int]], start: int) -> Dict[str, Any]:
    """The effective number of independent positions per bar: the participation ratio of the held pairs' return
    correlations over the trailing window (the comparison harness's measure, diagnostic only)."""
    cfg = {"exposure": GATE_DEFAULTS["independent_positions"]}
    vals, missing = [], 0
    for i, cols in enumerate(held):
        mask = np.zeros(len(panel.symbols), dtype=bool)
        mask[cols] = True
        v = U._effective_positions(panel.upto(start + i), mask, cfg)
        if v is None:
            missing += 1
        else:
            vals.append(float(v))
    return {"bars": len(held), "bars_unavailable": missing, "mean": float(np.mean(vals)) if vals else None,
            "min": float(np.min(vals)) if vals else None, "max": float(np.max(vals)) if vals else None,
            "mean_positions_held": float(np.mean([len(c) for c in held])) if held else None,
            "method": "participation ratio of the correlation matrix of the held pairs' daily returns over the "
                      f"trailing {cfg['exposure']['corr_lookback_bars']} bars (at least "
                      f"{cfg['exposure']['corr_min_rows']} complete rows); diagnostic only"}


def _secondary(plan, led, plan_sha, outcomes, stats) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Each arm against its own buy and hold, with mean net > 0 and DSR >= 0.95 over the cumulative population."""
    SD = U.SD
    sharpe, moments, absent = {}, {}, []
    for psha in sorted(led["registrations"]):
        for arm in U.ARMS:
            tid = f"{psha}:{arm}"
            if psha == plan_sha:
                net = outcomes[arm]["series"]["net"]
            elif led["evaluations"].get(psha, {}).get("status") == "EVALUATED":
                net = led["evaluations"][psha]["files"][f"{arm}.json"]["series"]["net"]
            else:
                absent.append(tid)
                continue
            try:
                moments[tid] = SD.sharpe_moments(net)
                sharpe[tid] = moments[tid].sharpe
            except (SD.StatsInputError, SD.DegenerateInput):
                absent.append(tid)
    pop, why = None, None
    if absent:
        why = f"registered arms without a Sharpe ratio: {absent}"
    else:
        try:
            pop = SD.TrialPopulation(name="paper-test cumulative arm population", sharpe_by_trial=sharpe,
                                     declared_n=len(sharpe), periods_per_year=365.0,
                                     source="every arm registered in the paper-access state")
            _ = pop.variance
        except (SD.StatsInputError, SD.DegenerateInput) as e:
            pop, why = None, str(e)
    alpha, bar = plan["config"]["test"]["holm_alpha"], GATE_DEFAULTS["dsr"]["bar"]
    out = {}
    for arm in U.ARMS:
        tid = f"{plan_sha}:{arm}"
        vs = stats["vs_baseline"][arm]
        adj = stats["holm_adjusted"][f"{arm}_vs_baseline"]
        dsr = None
        if pop is not None:
            r = SD.deflated_sharpe(pop, tid, moments[tid])
            dsr = {"dsr": r.dsr, "z": r.z, "sr0": r.sr0, "sharpe": r.sharpe, "n_trials": r.n_trials}
        reasons = []
        if adj > alpha:
            reasons.append(f"Holm-adjusted p {adj:.4f} > {alpha}")
        if vs["ci_low"] <= 0:
            reasons.append("bootstrap lower bound of mean(arm - buy and hold) <= 0")
        if outcomes[arm]["metrics"]["mean_net"] <= 0:
            reasons.append("mean net return <= 0")
        if dsr is None:
            reasons.append(f"DSR unavailable ({why}); the gate fails closed")
        elif dsr["dsr"] < bar:
            reasons.append(f"DSR {dsr['dsr']:.3f} < {bar}")
        out[arm] = {"trial_id": tid, "vs_baseline": vs, "holm_adjusted_p": adj, "dsr": dsr, "met": not reasons,
                    "reasons": reasons or ["all secondary checks met"]}
    popinfo = {"n_trials": pop.n if pop else None, "fingerprint": pop.fingerprint if pop else None,
               "trial_ids": sorted(sharpe) + sorted(absent), "unavailable": why, "bar": bar}
    return out, popinfo


def _write_eval(st, plan_sha, files, status, label, now):
    d = st.sub("evaluations", plan_sha)
    data = {k: MI._json_bytes(v) for k, v in sorted(files.items())}
    for name, b in data.items():
        st._put(os.path.join(d, name), b)
    st._append("EVALUATED", now, plan_sha256=plan_sha, files={k: sha256_bytes(v) for k, v in data.items()},
               status=status, label=label)


def evaluate(plan_sha: str, anchor_sha256: str, intake_state: str, calibration_state: str,
             state_dir: Optional[str] = None, now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or utcnow()
    check_single_route()
    st = AccessState(state_dir)
    with held_lock(st.lock_path):
        led = st.ledger()
        base = {"command": "evaluate", "plan_sha256": plan_sha, "now": iso(now)}
        if plan_sha in led["evaluations"]:
            ev = led["evaluations"][plan_sha]
            return {**base, "status": "ALREADY_EVALUATED", "exit_code": EXIT_OK, "evaluation_status": ev["status"],
                    "label": ev["files"]["evaluation.json"]["label"], "problems": []}
        reg = led["registrations"].get(plan_sha)
        if reg is None:
            return {**base, **st.reject("evaluate", plan_sha, [_p("NOT_REGISTERED", "no registered plan has this "
                                                                  "SHA-256")], now)}
        lk, P = _gate_problems(led, plan_sha, anchor_sha256, now)
        plan, r = lk["plan"], reg["record"]
        appr = led["approvals"].get(plan_sha)
        if appr is None:
            P.append(_p("APPROVAL_MISSING", "no typed approval is recorded for this registration (G7)"))
        last = date.fromisoformat(r["evaluation"]["holdout_last"])
        if now < MI.due_from(last):
            P.append(_p("NOT_YET_DUE", f"the evaluation is due from {r['evaluation']['due']} (the last holdout day "
                        "plus the 7-day wait) (G2)"))
        members = r["arms"]["broad"]["symbols"]
        if set(r["arms"]["narrow"]["symbols"]) - set(members):
            raise Refusal("STATE_INTEGRITY", "the narrow arm is not inside the broad arm")
        cands = plan["candidates"]["symbols"]
        iled, missing, void = None, {}, []
        if not P:
            iled = MI.IntakeState(intake_state).ledger()
            P += _inputs(plan, lk, intake_state, calibration_state, iled)
            for s in sorted(cands):
                got = iled["series"].get((MI.WARMUP, s))
                if (got["fingerprint"] if got else None) != r["warmup"]["fingerprints"][s]:
                    P.append(_p("INPUT_MISMATCH", f"{s}: the WARMUP series changed since the registration", s))
            ha = iled["holdout_access"]
            if ha is not None and ha["record"]["plan_sha256"] != plan_sha:
                raise Refusal("HOLDOUT_REUSED", "the holdout was already opened for another plan (G6)")
        if not P:
            missing = missing_days(iled, MI.HOLDOUT, members, MI.HOLDOUT_FIRST, last)
            pending, void = void_data(missing, now)
            if pending:
                P.append(_p("NOT_YET_DUE", f"holdout data for {', '.join(pending)} may still arrive (G2)"))
        if P:
            return {**base, **st.reject("evaluate", plan_sha, _sorted(P), now)}
        common = {"plan_sha256": plan_sha, "mode": plan["mode"], "registration_sha256": reg["sha256"],
                  "approval_sha256": appr["sha256"], "anchor_sha256": lk["anchor_sha256"], "gate_text": GATES,
                  "evidence": lk["lock"]["label"], **{k: False for k in FLAGS_FALSE}}
        if void:
            ev = {"schema": EVALUATION_SCHEMA, "status": "VOID_DATA", "label": "VOID_DATA", **common,
                  "holdout": {"window": [MI.HOLDOUT_FIRST.isoformat(), last.isoformat()], "opened": False,
                              "missing_days": _dates(missing), "void_data": void},
                  "gates": {"G1": "passed", "G2": "passed", "G3": "passed at registration", "G4": "VOID_DATA",
                            "G5": "passed", "G6": "passed (the holdout stays unopened)", "G7": "passed"},
                  "note": "at least 50% of the active pairs miss the same due holdout day: the evaluation is void and "
                          "nothing is run through forced exits; the holdout was not opened and no holdout bar was "
                          "read; a new plan would need a new approval"}
            _write_eval(st, plan_sha, {"evaluation.json": ev}, "VOID_DATA", "VOID_DATA", now)
            return {**base, "status": "VOID_DATA", "exit_code": EXIT_OK, "void_data": void, "problems": []}

        # ---- open the holdout once (the intake records it), then read it under that record only
        hold = {s: iled["series"][(MI.HOLDOUT, s)]["fingerprint"] for s in members
                if (MI.HOLDOUT, s) in iled["series"]}
        rec = {"schema": MI.ACCESS_SCHEMA, "opened_by": MI.HOLDOUT_OPENER, "mode": plan["mode"],
               "plan_sha256": plan_sha, "registration_sha256": reg["sha256"], "approval_sha256": appr["sha256"],
               "anchor_sha256": lk["anchor_sha256"],
               "window": {"first": MI.HOLDOUT_FIRST.isoformat(), "last": last.isoformat()}, "symbols": hold}
        istate = MI.IntakeState(intake_state)
        opened = istate.open_holdout(MI._json_bytes(rec), now)
        t0 = time.monotonic()
        reader = istate.reader(holdout_access=opened["access_sha256"])
        wrows, wfps = _warm_rows(reader, plan, cands)
        if wfps != r["warmup"]["fingerprints"]:
            raise Refusal("INPUT_MISMATCH", "the WARMUP series changed while reading")
        rows = {s: list(wrows[s]) for s in members}
        for s in sorted(hold):
            rows[s] += RD.csv_to_rows(reader.read_series(MI.HOLDOUT, s)["csv"])
        reader.confirm()
        if _screen(plan, wrows) != r["screen"]:
            P.append(_p("SCREEN_MISMATCH", "the warm-up screen no longer reproduces the registered one (G3)"))
        pv = view(plan, members)
        panel = PW.build_panel(pv, rows, last)
        start, end = MI.WARMUP_BARS, MI.WARMUP_BARS + plan["protocol"]["holdout_bars"]
        ca = PW.cost_arrays(panel, lk["lock"]["costs"])
        outcomes, diag = {}, {}
        for arm in U.ARMS:
            if P:
                break
            outcomes[arm] = PW.arm_outcome(panel, plan, r, arm, ca, start, end)
            sim = PW.simulate(panel, r["arms"][arm]["symbols"], start, end, plan["config"], ca, record_held=True)
            if sim["net"].tolist() != outcomes[arm]["series"]["net"]:
                raise Refusal("STATE_INTEGRITY", "the diagnostic simulation differs from the evaluation")
            diag[arm] = _effective(panel, sim["held"], start)
            if not np.std(outcomes[arm]["series"]["net"]) > 0:
                P.append(_p("NO_EXPOSURE", f"the {arm} arm never held a position in the holdout"))
            if time.monotonic() - t0 > plan["budgets"]["max_seconds"]:
                P.append(_p("BUDGET_EXCEEDED", f"more than max_seconds {plan['budgets']['max_seconds']}"))
        if P:
            return {**base, "holdout_access_sha256": opened["access_sha256"],
                    **st.reject("evaluate", plan_sha, _sorted(P), now)}
        stats = PW.paired(plan, outcomes, plan_sha[:16])
        name = LABELS[stats["label"]]
        label = ("FIXTURE_" + name) if plan["mode"] == FIXTURE else name
        secondary, population = _secondary(plan, led, plan_sha, outcomes, stats)
        ev = {"schema": EVALUATION_SCHEMA, "status": "EVALUATED", "label": label, **common,
              "holdout": {"window": [MI.HOLDOUT_FIRST.isoformat(), last.isoformat()], "opened": True,
                          "access_sha256": opened["access_sha256"], "fingerprints": dict(sorted(hold.items())),
                          "missing_days": _dates(missing), "void_data": []},
              "window": {"start_index": start, "end_index": end, "first_open_ms": panel.open_ms(start),
                         "last_open_ms": panel.open_ms(end - 1)},
              "costs": {"model": lk["lock"]["costs"]["model"],
                        "calibration_sha256": lk["lock"]["costs"]["calibration_sha256"],
                        "status": lk["lock"]["costs"]["status"]},
              "market_proxy": "equal-weight mean of the broad arm's pairs (the evaluation panel)",
              "arms": {a: {"symbols": outcomes[a]["symbols"], "series_sha256": outcomes[a]["series_sha256"],
                           "metrics": outcomes[a]["metrics"]} for a in U.ARMS},
              "primary": {"label": label, "paired": stats["paired"], "holm_adjusted": stats["holm_adjusted"]},
              "secondary": secondary, "dsr_population": population,
              "diagnostics": {"independent_positions": diag},
              "gates": {g: "passed" for g in GATES},
              "allowed_conclusion": "at most: arm X was better net of calibrated costs in this paper test, and only "
                                    "with a significant primary or secondary result, net > 0 under the 2x cost "
                                    "stress and an anchored verification; never a live-trading claim"}
        _write_eval(st, plan_sha, {"evaluation.json": ev, "narrow.json": outcomes["narrow"],
                                   "broad.json": outcomes["broad"]}, "EVALUATED", label, now)
        return {**base, "status": "EVALUATED", "exit_code": EXIT_OK, "label": label, "paired": stats["paired"],
                "holdout_access_sha256": opened["access_sha256"], "problems": []}


def status(state_dir: Optional[str] = None, now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or utcnow()
    st = AccessState(state_dir)
    out = {"command": "status", "now": iso(now), "state_dir": st.dir, "real_access_enabled": REAL_ACCESS_ENABLED,
           "real_holdout_serving": MI.REAL_HOLDOUT_SERVING, "gates": GATES, "gate_defaults": GATE_DEFAULTS,
           "rl1_confirmatory_start": RD.CONFIRMATORY_START}
    try:
        led = st.ledger()
    except Refusal as r:
        return {**out, "status": "INTEGRITY_FAILURE", "exit_code": EXIT_REFUSED, "problems": [_p(r.code, r.detail)]}
    return {**out, "status": "OK", "exit_code": EXIT_OK, "problems": [],
            "plans": {k: {"mode": v["plan"]["mode"], "locked_at": v["lock"]["locked_at"],
                          "anchor_sha256": v["anchor_sha256"], "registered": k in led["registrations"],
                          "approved": k in led["approvals"],
                          "evaluation": led["evaluations"][k]["status"] if k in led["evaluations"] else None}
                      for k, v in sorted(led["locks"].items())},
            "rejections": led["rejections"]}


def main(argv: Optional[List[str]] = None) -> int:
    ap = MI._Parser(prog="python -m core.paper_access", description=__doc__.split("\n")[0])
    ap.add_argument("--state-dir", default=None, help="paper-access state folder (default state/paper_access)")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("lock", help="lock a plan (once, before 2027-01-01)")
    p.add_argument("--plan", required=True, help=f"folder holding {PLAN_NAME}")
    for name, h in (("register", "register the locked plan (from 2027-05-01)"),
                    ("evaluate", "the single evaluation (opens the holdout once)")):
        p = sub.add_parser(name, help=h)
        p.add_argument("--plan", required=True, help="the locked plan's SHA-256")
        p.add_argument("--anchor-sha256", required=True, help="ANCHOR.txt's SHA-256, typed from the external anchor")
    for name in ("lock", "register", "evaluate"):
        sp = sub.choices[name]
        sp.add_argument("--intake-state", required=True)
        sp.add_argument("--calibration-state", required=True)
    p = sub.add_parser("approve", help="record the typed approval (once)")
    p.add_argument("--approval", required=True, help=f"folder holding {APPROVAL_NAME}")
    sub.add_parser("status", help="locked, registered, approved and evaluated plans (read-only)")
    a = ap.parse_args(argv)
    if not a.cmd:
        ap.error("a command is required")
    try:
        if a.cmd == "lock":
            out = lock(a.plan, a.intake_state, a.calibration_state, a.state_dir)
        elif a.cmd == "register":
            out = register(a.plan, a.anchor_sha256, a.intake_state, a.calibration_state, a.state_dir)
        elif a.cmd == "approve":
            out = approve(a.approval, a.state_dir)
        elif a.cmd == "evaluate":
            out = evaluate(a.plan, a.anchor_sha256, a.intake_state, a.calibration_state, a.state_dir)
        else:
            out = status(a.state_dir)
    except Refusal as r:
        out = {"command": a.cmd, "status": "REFUSED", "exit_code": EXIT_REFUSED, "problems": [_p(r.code, r.detail)]}
    except StoreBusy as e:
        out = {"command": a.cmd, "status": "REFUSED", "exit_code": EXIT_REFUSED, "problems": [_p("BUSY", str(e))]}
    print(json.dumps(out, indent=1, sort_keys=True))
    return out["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
