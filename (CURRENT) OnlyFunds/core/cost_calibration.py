"""Offline cost calibration for the paper-test setup (Binance spot, USDT, regular tier). No LLM, no network.

**Flow:** each step is a separate command, and each refuses to run if anything it pinned has changed.
1. ``preregister --plan <folder> --intake-state <S>``: pins, **before any computation**:
   - the plan (``CALIBRATION_PLAN.json``: method id and version, mode, sample, parameters and budgets);
   - the fee evidence file;
   - the SHA-256 of the method's source files;
   - the intake policy hash and the fingerprint of every sampled EXPLORATION series.
   An identical repeat writes nothing.
2. ``run --plan <plan sha256> --intake-state <S>``: re-checks all of that, then computes, within the budgets:
   - the per-pair half-spread (Abdi-Ranaldo close-high-low estimator, floored by liquidity tier);
   - volatility-scaled square-root impact, ``impact = Y * sigma_daily * sqrt(trade / ADV)``.
   It writes ``runs/<plan sha256>/``: ``report.json`` plus ``calibration/``, a folder in the intake's
   ``COST_CALIBRATION.json`` format. A repeat writes nothing.
3. ``readiness``: machine-readable readiness for paper-test wiring, with the exact next commands.

**Modes:**
- ``FIXTURE``: fixture symbols (``ZZ…USDT``) and fixture evidence (the file must contain ``FIXTURE``) only. Every
  component is labelled ``UNCALIBRATED_FIXTURE``, which the intake refuses to pin. Never eligible for real
  evaluation.
- ``REAL``: needs actual regular-tier fee evidence (no ``FIXTURE`` marker) and an eligible development sample (real
  symbols, EXPLORATION only, from an intake state that passes a full verify). Only one REAL plan may be
  preregistered per state. Its output is ``CALIBRATED`` and can be pinned by ``market_intake pin-calibration``.

The intake (``core.market_intake``) is the only data path: series are read through it, one role at a time, and
WARMUP and HOLDOUT are refused here. RL1 and the confirmatory gates are not touched.

**Exit codes:** 0 done, already done or ready; 2 rejected or not ready; 15 refused (state integrity, changed method
source, unsafe folder, lock busy or a usage error).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Tuple

from core import market_intake as MI
from core.research_engine import datasets as RD
from core.research_engine.jobs import (GENESIS, StoreBusy, canonical, digest_line, held_lock, iso, parse_iso,
                                       sha256_bytes, utcnow)

APP_ROOT = MI.APP_ROOT
METHOD = {"id": "of2.cost_calibration", "version": 1,
          "spread": "Abdi-Ranaldo close-high-low half-spread over the trailing lookback, floored by ADV tier",
          "impact": "square-root: Y * sigma_daily(trailing lookback, log returns, n-1) * sqrt(trade / ADV)",
          "adv": "median quote volume (close * base volume) over the trailing lookback",
          "fee": "taker and maker per side, transcribed from the pinned fee evidence"}
METHOD_SOURCES = ("core/cost_calibration.py", "core/market_intake.py", "core/research_engine/datasets.py",
                  "core/research_engine/jobs.py")
PLAN_SCHEMA = "of2.calibration_plan.v1"
PLAN_NAME = "CALIBRATION_PLAN.json"
FIXTURE, REAL = "FIXTURE", "REAL"
FIXTURE_PREFIX = "ZZ"                     # symbols reserved for fixtures; REAL plans may not use them
FIXTURE_MARKER = b"FIXTURE"
UNCALIBRATED = "UNCALIBRATED_FIXTURE"
EXIT_OK, EXIT_REJECTED, EXIT_REFUSED = 0, 2, 15
Refusal = MI.Refusal
_p, _sorted = MI._p, MI._sorted


def default_state_dir() -> str:
    return os.path.join(os.environ.get("OF2_STATE_DIR") or os.path.join(APP_ROOT, "state"), "cost_calibration")


def method_source_hashes() -> Dict[str, str]:
    out = {}
    for rel in METHOD_SOURCES:
        with open(os.path.join(APP_ROOT, *rel.split("/")), "rb") as f:
            out[rel] = hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
    return out


def _num(v, positive=True) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and (v > 0 or not positive)


# ===================================================================================== plan validation
def check_plan(plan: Any, folder: str, intake_led: Dict[str, Any], intake_ok_full: bool,
               now: datetime) -> Tuple[List[Dict[str, str]], Dict[str, bytes]]:
    """All problems with a plan and its inputs (empty = acceptable), and the evidence bytes."""
    f = PLAN_NAME
    keys = {"schema", "method", "mode", "venue", "quote", "fee_basis", "prepared_by", "sample", "parameters",
            "fee_evidence", "budgets"}
    if not isinstance(plan, dict) or set(plan) != keys:
        return [_p("PLAN_SCHEMA", f"the plan must have exactly the keys {sorted(keys)}", f)], {}
    P: List[Dict[str, str]] = []
    for k, v in (("schema", PLAN_SCHEMA), ("venue", "binance_spot"), ("quote", "USDT"),
                 ("fee_basis", "regular_tier")):
        if plan[k] != v:
            P.append(_p("PLAN_SCHEMA", f"{k} must be {v!r}", f))
    if plan["method"] != {"id": METHOD["id"], "version": METHOD["version"]}:
        P.append(_p("METHOD_MISMATCH", f"method must be {{'id': {METHOD['id']!r}, 'version': {METHOD['version']}}}",
                    f))
    mode = plan["mode"]
    if mode not in (FIXTURE, REAL):
        P.append(_p("PLAN_SCHEMA", "mode must be FIXTURE or REAL", f))
    if not isinstance(plan["prepared_by"], str) or not plan["prepared_by"].strip():
        P.append(_p("PLAN_SCHEMA", "prepared_by must be named", f))

    # ---- sample: EXPLORATION only, pinned fingerprints
    s = plan["sample"]
    if not isinstance(s, dict) or set(s) != {"role", "window_end", "symbols"}:
        P.append(_p("PLAN_SCHEMA", "sample must have exactly role, window_end and symbols", f))
    else:
        if s["role"] != MI.EXPLORATION:
            P.append(_p("ROLE_REFUSED", f"the sample role must be EXPLORATION; {s['role']!r} (WARMUP, HOLDOUT, "
                        "CONSUMED or any other) is never used for calibration", f))
        try:
            end = date.fromisoformat(s["window_end"])
            if end > MI.EXPLORATION_LAST:
                P.append(_p("ROLE_REFUSED", f"window_end must be on or before {MI.EXPLORATION_LAST.isoformat()}", f))
        except (TypeError, ValueError):
            P.append(_p("PLAN_SCHEMA", "window_end must be a date", f))
        syms = s["symbols"]
        if not isinstance(syms, dict) or not syms:
            P.append(_p("PLAN_SCHEMA", "symbols must map each symbol to its intake series fingerprint", f))
        else:
            for sym, fp in sorted(syms.items()):
                if not MI.SYMBOL_RE.fullmatch(sym):
                    P.append(_p("PLAN_SCHEMA", f"{sym!r} is not a USDT pair", f))
                    continue
                fixture_sym = sym.startswith(FIXTURE_PREFIX)
                if mode == REAL and fixture_sym:
                    P.append(_p("NOT_ELIGIBLE", f"{sym} is a fixture symbol; a REAL plan needs real pairs", f))
                if mode == FIXTURE and not fixture_sym:
                    P.append(_p("PLAN_SCHEMA", f"{sym}: FIXTURE plans use only {FIXTURE_PREFIX}… symbols", f))
                series = intake_led["series"].get((MI.EXPLORATION, sym))
                if series is None:
                    P.append(_p("INPUT_MISSING", f"{sym} has no EXPLORATION series in the intake", f))
                elif series["fingerprint"] != fp:
                    P.append(_p("INPUT_MISMATCH", f"{sym}: the intake series fingerprint differs from the plan "
                                "(the series changed or the plan is stale)", f))
    if mode == REAL and not intake_ok_full:
        P.append(_p("NOT_ELIGIBLE", "the intake state does not pass a full verify"))

    # ---- parameters
    pr = plan["parameters"]
    if not isinstance(pr, dict) or set(pr) != {"lookback_bars", "impact_y", "spread_floor_tiers"}:
        P.append(_p("PLAN_SCHEMA", "parameters must be exactly lookback_bars, impact_y and spread_floor_tiers", f))
    else:
        if not isinstance(pr["lookback_bars"], int) or isinstance(pr["lookback_bars"], bool) or \
                not 20 <= pr["lookback_bars"] <= 1000:
            P.append(_p("PLAN_SCHEMA", "lookback_bars must be an integer from 20 to 1000", f))
        if not _num(pr["impact_y"]):
            P.append(_p("PLAN_SCHEMA", "impact_y must be an explicit positive number", f))
        t = pr["spread_floor_tiers"]
        ok = isinstance(t, list) and t and all(isinstance(x, dict) and set(x) == {"min_adv_quote",
                                                                                  "floor_half_spread"}
                                               and _num(x["min_adv_quote"], False) and x["min_adv_quote"] >= 0
                                               and _num(x["floor_half_spread"]) for x in t)
        if not ok or [x["min_adv_quote"] for x in t] != sorted({x["min_adv_quote"] for x in t}, reverse=True) \
                or t[-1]["min_adv_quote"] != 0:
            P.append(_p("PLAN_SCHEMA", "spread_floor_tiers must be explicit {min_adv_quote, floor_half_spread} "
                        "tiers, strictly descending by min_adv_quote and ending at 0", f))

    # ---- budgets
    b = plan["budgets"]
    if not isinstance(b, dict) or set(b) != {"max_symbols", "max_total_bars", "max_seconds"} or not all(
            _num(v) for v in b.values()) or not all(isinstance(b[k], int) for k in ("max_symbols", "max_total_bars")):
        P.append(_p("PLAN_SCHEMA", "budgets must be exactly positive max_symbols, max_total_bars (integers) and "
                    "max_seconds", f))

    # ---- fee evidence
    ev_raw: Dict[str, bytes] = {}
    fe = plan["fee_evidence"]
    fkeys = {"path", "sha256", "kind", "tier", "as_of", "taker_per_side", "maker_per_side", "fixture"}
    if not isinstance(fe, dict) or set(fe) != fkeys:
        P.append(_p("FEE_EVIDENCE", f"fee_evidence must have exactly the keys {sorted(fkeys)}", f))
    else:
        if fe["kind"] != "regular_tier_fee_schedule_capture" or fe["tier"] != "regular":
            P.append(_p("FEE_EVIDENCE", "fee evidence must be a regular-tier fee schedule capture", f))
        if not (_num(fe["taker_per_side"]) and _num(fe["maker_per_side"])) or fe["taker_per_side"] >= 0.05 \
                or fe["maker_per_side"] >= 0.05:
            P.append(_p("FEE_EVIDENCE", "taker and maker fees must be explicit fractions per side, above 0 and "
                        "below 0.05", f))
        try:
            if date.fromisoformat(fe["as_of"]) > now.date():
                P.append(_p("FEE_EVIDENCE", "the fee evidence as_of date is in the future", f))
        except (TypeError, ValueError):
            P.append(_p("FEE_EVIDENCE", "as_of must be a date", f))
        if fe["fixture"] is not (mode == FIXTURE):
            P.append(_p("FEE_EVIDENCE" if mode == FIXTURE else "NOT_ELIGIBLE",
                        "fee_evidence.fixture must be true in FIXTURE mode and false in REAL mode", f))
        path = fe["path"]
        if not isinstance(path, str) or not MI.EVIDENCE_PATH_RE.fullmatch(path) or \
                path in (PLAN_NAME, MI.CALIBRATION_NAME, "calibration_table.csv"):
            P.append(_p("UNSAFE_PATH", "unsafe fee evidence path", str(path)[:200]))
        elif not isinstance(fe["sha256"], str) or not MI.HEX64_RE.fullmatch(fe["sha256"]):
            P.append(_p("FEE_EVIDENCE", "sha256 must be 64 lower-case hex characters", path))
        else:
            full = os.path.join(folder, *path.split("/"))
            try:
                data = MI._read_regular(full, MI.MAX_EVIDENCE_BYTES)
            except (OSError, ValueError) as e:
                P.append(_p("INPUT_MISSING", f"fee evidence cannot be read: {e}", path))
            else:
                if not MI._within(full, folder) or sha256_bytes(data) != fe["sha256"]:
                    P.append(_p("INPUT_MISMATCH", "the fee evidence SHA-256 does not match the plan", path))
                elif mode == REAL and FIXTURE_MARKER in data:
                    P.append(_p("NOT_ELIGIBLE", "the fee evidence is marked FIXTURE; a REAL plan needs the actual "
                                "regular-tier fee schedule capture", path))
                elif mode == FIXTURE and FIXTURE_MARKER not in data:
                    P.append(_p("FEE_EVIDENCE", "fixture evidence must contain the FIXTURE marker", path))
                else:
                    ev_raw[fe["sha256"]] = data
            P += [x for x in MI._scan_bundle(folder, {PLAN_NAME, path}) if x["code"] != "MISSING_FILE"]
    return _sorted(P), ev_raw


# ===================================================================================== computation
def calibrate_pair(rows: List[Dict[str, Any]], lookback: int, tiers: List[Dict[str, float]],
                   impact_y: float) -> Dict[str, Any]:
    """Per-pair spread and impact inputs from the last ``lookback + 1`` daily bars (oldest first)."""
    use = rows[-(lookback + 1):]
    c = [math.log(r["close"]) for r in use]
    eta = [(math.log(r["high"]) + math.log(r["low"])) / 2.0 for r in use]
    rets = [c[i] - c[i - 1] for i in range(1, len(c))]
    sigma = statistics.stdev(rets)
    adv = statistics.median([r["close"] * r["volume"] for r in use[1:]])
    prod = math.fsum((c[t] - eta[t]) * (c[t] - eta[t + 1]) for t in range(len(use) - 1)) / (len(use) - 1)
    raw_half = math.sqrt(max(0.0, 4.0 * prod)) / 2.0
    floor = next(x["floor_half_spread"] for x in tiers if adv >= x["min_adv_quote"])
    return {"bars_used": len(use), "first_open_ms": use[0]["created_at"], "last_open_ms": use[-1]["created_at"],
            "sigma_daily": sigma, "adv_quote": adv, "half_spread_raw": raw_half, "half_spread_floor": floor,
            "half_spread": max(raw_half, floor), "floored": raw_half < floor,
            "impact_coef_per_sqrt_quote": impact_y * sigma / math.sqrt(adv) if adv > 0 else None}


# ===================================================================================== state
class CalibrationState:
    def __init__(self, state_dir: Optional[str] = None, lock_timeout: float = 30.0):
        self.dir = MI._check_state_dir(state_dir or default_state_dir())
        self.journal_path = os.path.join(self.dir, "journal.jsonl")
        self.lock_path = os.path.join(self.dir, "calibration.lock")
        self.lock_timeout = lock_timeout

    def plan_dir(self, sha):
        return os.path.join(self.dir, "plans", sha)

    def run_dir(self, sha):
        return os.path.join(self.dir, "runs", sha)

    def journal(self) -> List[Dict[str, Any]]:
        if not os.path.lexists(self.journal_path):
            return []
        with open(self.journal_path, "rb") as f:
            lines = f.read().decode("utf-8").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        out, prev = [], GENESIS
        for i, line in enumerate(lines, 1):
            try:
                e = json.loads(line)
            except ValueError:
                raise Refusal("STATE_INTEGRITY", f"journal line {i} is not JSON")
            if not isinstance(e, dict) or e.get("prev_sha256") != prev:
                raise Refusal("STATE_INTEGRITY", f"journal line {i}: chain broken")
            prev = digest_line(line)
            out.append(e)
        return out

    def _append(self, event: str, now: datetime, **data) -> None:
        events = self.journal()
        head = GENESIS
        if events:
            with open(self.journal_path, "rb") as f:
                head = digest_line(f.read().decode("utf-8").rstrip("\n").split("\n")[-1])
        line = canonical({"event": event, "time": iso(now), **data, "prev_sha256": head})
        os.makedirs(self.dir, exist_ok=True)
        with open(self.journal_path, "ab") as f:
            f.write((line + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())

    _put = MI.IntakeState._put

    def ledger(self) -> Dict[str, Any]:
        plans, runs, rejections = {}, {}, 0
        for n, e in enumerate(self.journal(), 1):
            kind = e.get("event")
            try:
                if kind == "PREREGISTERED":
                    d = self.plan_dir(e["plan_sha256"])
                    raw = MI._read_regular(os.path.join(d, "registration.json"), MI.MAX_CALIBRATION_BYTES)
                    if sha256_bytes(raw) != e["registration_sha256"]:
                        raise ValueError("registration hash")
                    reg = json.loads(raw.decode("utf-8"))
                    for rel, sha in (("plan/" + PLAN_NAME, e["plan_sha256"]),
                                     ("plan/" + reg["fee_evidence"]["path"], reg["fee_evidence"]["sha256"])):
                        if sha256_bytes(MI._read_regular(os.path.join(d, *rel.split("/")), MI.MAX_EVIDENCE_BYTES)) \
                                != sha:
                            raise ValueError(rel)
                    plans[e["plan_sha256"]] = reg
                elif kind == "RUN_COMPLETED":
                    d = self.run_dir(e["plan_sha256"])
                    raw = MI._read_regular(os.path.join(d, "report.json"), MI.MAX_CALIBRATION_BYTES)
                    if sha256_bytes(raw) != e["report_sha256"]:
                        raise ValueError("report hash")
                    rep = json.loads(raw.decode("utf-8"))
                    for rel, sha in rep["outputs"].items():
                        if sha256_bytes(MI._read_regular(os.path.join(d, *rel.split("/")), MI.MAX_EVIDENCE_BYTES)) \
                                != sha:
                            raise ValueError(rel)
                    runs[e["plan_sha256"]] = rep
                elif kind == "REJECTED":
                    p = os.path.join(self.dir, "rejections", e["rejection_sha256"] + ".json")
                    if sha256_bytes(MI._read_regular(p, MI.MAX_CALIBRATION_BYTES)) != e["rejection_sha256"]:
                        raise ValueError("rejection record")
                    rejections += 1
                else:
                    raise ValueError(f"unknown event {kind!r}")
            except (OSError, ValueError, KeyError, TypeError) as ex:
                raise Refusal("STATE_INTEGRITY", f"journal line {n} ({kind}) failed its check ({ex})")
        return {"plans": plans, "runs": runs, "rejections": rejections}

    def reject(self, command: str, input_sha: Optional[str], problems, now: datetime) -> Dict[str, Any]:
        record = {"schema": "of2.cost_calibration_state.v1", "kind": f"{command}_rejection",
                  "input_sha256": input_sha, "method": METHOD, "problems": problems}
        data = MI._json_bytes(record)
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


def _intake(intake_state: str, full: bool) -> Tuple[MI.IntakeState, "MI.SeriesReader", Dict[str, Any], bool]:
    """The intake, one verified reader for this command's series reads, its ledger, and the full-check result."""
    st = MI.IntakeState(intake_state)
    reader = st.reader()
    led = reader.ledger
    ok_full = True
    if full:
        try:
            st.ledger(full=True)
        except Refusal:
            ok_full = False
    return st, reader, led, ok_full


# ===================================================================================== commands
def preregister(plan_folder: str, intake_state: str, state_dir: Optional[str] = None,
                now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or utcnow()
    state = CalibrationState(state_dir)
    folder = os.path.abspath(plan_folder)
    with held_lock(state.lock_path, state.lock_timeout):
        led = state.ledger()
        istate, _, iled, ok_full = _intake(intake_state, full=True)
        base = {"command": "preregister", "method": METHOD, "now": iso(now)}
        P: List[Dict[str, str]] = []
        raw, plan, psha = b"", None, None
        if MI._is_link(folder) or not os.path.isdir(folder) or MI._within(folder, state.dir) or \
                MI._within(state.dir, folder) or MI._within(folder, istate.dir):
            P.append(_p("UNSAFE_PATH", "the plan folder must be a real folder outside both state folders"))
        else:
            try:
                raw = MI._read_regular(os.path.join(folder, PLAN_NAME), MI.MAX_CALIBRATION_BYTES)
                psha = sha256_bytes(raw)
                plan = MI._strict_json(raw)
            except (OSError, ValueError, UnicodeDecodeError) as e:
                P.append(_p("PLAN_SCHEMA", f"{PLAN_NAME} unreadable or not strict JSON ({e})", PLAN_NAME))
        if psha in led["plans"]:
            return {**base, "status": "ALREADY_PREREGISTERED", "exit_code": EXIT_OK, "plan_sha256": psha,
                    "problems": []}
        ev: Dict[str, bytes] = {}
        if not P:
            cp, ev = check_plan(plan, folder, iled, ok_full, now)
            P += cp
        if not P and plan["mode"] == REAL and any(r["mode"] == REAL for r in led["plans"].values()):
            P.append(_p("CHANGED_IMMUTABLE_INPUT", "a REAL plan is already preregistered; only one is allowed"))
        if P:
            return {**base, **state.reject("preregister", psha, _sorted(P), now)}
        fe = plan["fee_evidence"]
        reg = {"schema": "of2.calibration_registration.v1", "plan_sha256": psha, "method": METHOD,
               "method_source_sha256": method_source_hashes(), "mode": plan["mode"],
               "intake_policy_sha256": MI.policy_sha256(), "intake_state": istate.dir,
               "sample": plan["sample"], "fee_evidence": {"path": fe["path"], "sha256": fe["sha256"]},
               "preregistered_at": iso(now), "eligible_for_real_evaluation": plan["mode"] == REAL}
        reg_bytes = MI._json_bytes(reg)
        d = state.plan_dir(psha)
        state._put(os.path.join(d, "plan", PLAN_NAME), raw)
        state._put(os.path.join(d, "plan", *fe["path"].split("/")), ev[fe["sha256"]])
        if os.path.lexists(os.path.join(d, "registration.json")):  # interrupted earlier attempt: keep its time
            reg_bytes = MI._read_regular(os.path.join(d, "registration.json"), MI.MAX_CALIBRATION_BYTES)
            if json.loads(reg_bytes.decode("utf-8")).get("plan_sha256") != psha:
                raise Refusal("STATE_INTEGRITY", "an unrelated registration file is in the way")
        state._put(os.path.join(d, "registration.json"), reg_bytes)
        state._append("PREREGISTERED", now, plan_sha256=psha, registration_sha256=sha256_bytes(reg_bytes),
                      mode=plan["mode"])
        return {**base, "status": "PREREGISTERED", "exit_code": EXIT_OK, "plan_sha256": psha, "mode": plan["mode"],
                "problems": []}


def _record(plan: Dict[str, Any], reg: Dict[str, Any], pairs: Dict[str, Dict[str, Any]],
            evidence: Dict[str, str]) -> Dict[str, Any]:
    """The intake's COST_CALIBRATION.json record. FIXTURE runs are labelled UNCALIBRATED_FIXTURE throughout."""
    status = "CALIBRATED" if plan["mode"] == REAL else UNCALIBRATED
    fe, pr = plan["fee_evidence"], plan["parameters"]
    win_end = plan["sample"]["window_end"]
    win_start = min(datetime.utcfromtimestamp(p["first_open_ms"] / 1000).date() for p in pairs.values()).isoformat()
    src = "FIXTURE (synthetic; not evidence)" if plan["mode"] == FIXTURE else "pinned regular-tier fee schedule"
    common = {"unit": "fraction of notional, per side", "evidence": [{"path": k, "sha256": v}
                                                                     for k, v in sorted(evidence.items())]}
    data = {"data_role": MI.EXPLORATION, "data_window": [win_start, win_end], "as_of": win_end}
    return {"schema": MI.CALIBRATION_SCHEMA, "venue": "binance_spot", "quote": "USDT", "fee_basis": "regular_tier",
            "prepared_by": plan["prepared_by"], "prepared_at": reg["preregistered_at"],
            "components": {
                "fee": {**common, "status": status, "model": "taker_and_maker_per_side",
                        "parameters": {"taker_per_side": fe["taker_per_side"], "maker_per_side": fe["maker_per_side"]},
                        "source": src, "as_of": fe["as_of"],
                        "evidence": [{"path": fe["path"], "sha256": fe["sha256"]}]},
                "spread": {**common, **data, "status": status, "model": METHOD["spread"],
                           "parameters": {s: p["half_spread"] for s, p in sorted(pairs.items())},
                           "source": f"{METHOD['id']} v{METHOD['version']} on intake EXPLORATION series"},
                "slippage": {**common, **data, "status": status, "model": METHOD["impact"],
                             "parameters": {"Y": pr["impact_y"],
                                            **{f"{s}.sigma_daily": p["sigma_daily"] for s, p in sorted(pairs.items())},
                                            **{f"{s}.adv_quote": p["adv_quote"] for s, p in sorted(pairs.items())}},
                             "source": f"{METHOD['id']} v{METHOD['version']} on intake EXPLORATION series"}}}


def run(plan_sha: str, intake_state: str, state_dir: Optional[str] = None,
        now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or utcnow()
    state = CalibrationState(state_dir)
    with held_lock(state.lock_path, state.lock_timeout):
        led = state.ledger()
        base = {"command": "run", "plan_sha256": plan_sha, "method": METHOD, "now": iso(now)}
        if plan_sha in led["runs"]:
            rep = led["runs"][plan_sha]
            return {**base, "status": "ALREADY_COMPUTED", "exit_code": EXIT_OK, "problems": [],
                    "calibration_sha256": rep["calibration_sha256"], "mode": rep["mode"]}
        reg = led["plans"].get(plan_sha)
        if reg is None:
            return {**base, **state.reject("run", plan_sha, [_p("NOT_PREREGISTERED", "no preregistered plan has this "
                                                                "SHA-256; preregister it first")], now)}
        if method_source_hashes() != reg["method_source_sha256"]:
            raise Refusal("METHOD_SOURCE_CHANGED", "the method's source files differ from the preregistered hashes; "
                          "preregister a new plan for changed code")
        pdir = os.path.join(state.plan_dir(plan_sha), "plan")
        plan = json.loads(MI._read_regular(os.path.join(pdir, PLAN_NAME), MI.MAX_CALIBRATION_BYTES).decode("utf-8"))
        _, reader, iled, ok_full = _intake(intake_state, full=plan["mode"] == REAL)
        P, _ = check_plan(plan, pdir, iled, ok_full, now)
        P = [x for x in P if x["code"] != "UNLISTED_FILE"]
        if MI.policy_sha256() != reg["intake_policy_sha256"]:
            P.append(_p("INPUT_MISMATCH", "the intake policy differs from the preregistered one"))
        b, pr = plan["budgets"], plan["parameters"]
        syms = sorted(plan["sample"]["symbols"])
        if len(syms) > b["max_symbols"]:
            P.append(_p("BUDGET_EXCEEDED", f"{len(syms)} symbols > max_symbols {b['max_symbols']}"))
        if P:
            return {**base, **state.reject("run", plan_sha, _sorted(P), now)}
        t0, total, pairs = time.monotonic(), 0, {}
        end_ms = int(datetime.fromisoformat(plan["sample"]["window_end"] + "T00:00:00+00:00").timestamp()) * 1000
        for sym in syms:
            series = reader.read_series(MI.EXPLORATION, sym)        # re-hashed as it is read
            if series["fingerprint"] != plan["sample"]["symbols"][sym]:
                raise Refusal("INPUT_MISMATCH", f"{sym}: the intake series changed after the plan was checked")
            rows = [r for r in RD.csv_to_rows(series["csv"]) if r["created_at"] <= end_ms]
            need = pr["lookback_bars"] + 1
            if len(rows) < need or rows[-1]["created_at"] != end_ms:
                P.append(_p("INSUFFICIENT_HISTORY", f"{sym}: needs {need} bars ending {plan['sample']['window_end']}"
                            f", has {len(rows)} ending earlier or fewer", sym))
                continue
            total += need
            if total > b["max_total_bars"]:
                P.append(_p("BUDGET_EXCEEDED", f"more than max_total_bars {b['max_total_bars']} bars"))
                break
            if time.monotonic() - t0 > b["max_seconds"]:
                P.append(_p("BUDGET_EXCEEDED", f"more than max_seconds {b['max_seconds']}"))
                break
            res = calibrate_pair(rows, pr["lookback_bars"], pr["spread_floor_tiers"], pr["impact_y"])
            if not (res["sigma_daily"] > 0 and res["adv_quote"] > 0):
                P.append(_p("DEGENERATE_SERIES", f"{sym}: zero volatility or zero volume in the lookback", sym))
                continue
            pairs[sym] = res
        reader.confirm()                       # the intake ledger is unchanged and still verifies
        if P:
            return {**base, **state.reject("run", plan_sha, _sorted(P), now)}
        table = ["symbol,bars_used,first_open_ms,last_open_ms,sigma_daily,adv_quote,half_spread_raw,"
                 "half_spread_floor,half_spread,floored,impact_coef_per_sqrt_quote"]
        table += [f"{s},{p['bars_used']},{p['first_open_ms']},{p['last_open_ms']},{p['sigma_daily']!r},"
                  f"{p['adv_quote']!r},{p['half_spread_raw']!r},{p['half_spread_floor']!r},{p['half_spread']!r},"
                  f"{str(p['floored']).lower()},{p['impact_coef_per_sqrt_quote']!r}" for s, p in sorted(pairs.items())]
        table_bytes = ("\n".join(table) + "\n").encode("ascii")
        plan_bytes = MI._read_regular(os.path.join(pdir, PLAN_NAME), MI.MAX_CALIBRATION_BYTES)
        fe = plan["fee_evidence"]
        fee_bytes = MI._read_regular(os.path.join(pdir, *fe["path"].split("/")), MI.MAX_EVIDENCE_BYTES)
        evidence = {"calibration_table.csv": sha256_bytes(table_bytes), PLAN_NAME: sha256_bytes(plan_bytes)}
        record = MI._json_bytes(_record(plan, reg, pairs, evidence))
        out = {"calibration/" + MI.CALIBRATION_NAME: record, "calibration/calibration_table.csv": table_bytes,
               "calibration/" + PLAN_NAME: plan_bytes, "calibration/" + fe["path"]: fee_bytes}
        d = state.run_dir(plan_sha)
        for rel, data in sorted(out.items()):
            state._put(os.path.join(d, *rel.split("/")), data)
        report = {"schema": "of2.calibration_run.v1", "plan_sha256": plan_sha, "mode": plan["mode"],
                  "method": METHOD, "method_source_sha256": reg["method_source_sha256"],
                  "intake_policy_sha256": reg["intake_policy_sha256"], "sample": plan["sample"],
                  "calibration_sha256": sha256_bytes(record),
                  "outputs": {rel: sha256_bytes(data) for rel, data in sorted(out.items())},
                  "budget_use": {"symbols": len(pairs), "bars": total},
                  "pairs": pairs, "eligible_for_real_evaluation": plan["mode"] == REAL,
                  "label": "CALIBRATED from real inputs" if plan["mode"] == REAL else
                  "UNCALIBRATED_FIXTURE: synthetic fixture inputs; ineligible for any real evaluation; the intake "
                  "refuses to pin it"}
        rep_bytes = MI._json_bytes(report)
        state._put(os.path.join(d, "report.json"), rep_bytes)
        state._append("RUN_COMPLETED", now, plan_sha256=plan_sha, report_sha256=sha256_bytes(rep_bytes),
                      calibration_sha256=report["calibration_sha256"], mode=plan["mode"])
        return {**base, "status": "COMPUTED", "exit_code": EXIT_OK, "problems": [], "mode": plan["mode"],
                "calibration_sha256": report["calibration_sha256"], "calibration_folder": os.path.join(d, "calibration"),
                "label": report["label"]}


def readiness(intake_state: Optional[str], state_dir: Optional[str] = None,
              now: Optional[datetime] = None) -> Dict[str, Any]:
    """Read-only: what is in place for paper-test wiring, and the exact next commands."""
    now = now or utcnow()
    state = CalibrationState(state_dir)
    out: Dict[str, Any] = {"command": "readiness", "method": METHOD, "now": iso(now), "state_dir": state.dir}
    try:
        led = state.ledger()
        changed = None
        ist = MI.status(intake_state, now=now, full=True) if intake_state else None
    except Refusal as r:
        return {**out, "status": "REFUSED", "exit_code": EXIT_REFUSED, "problems": [_p(r.code, r.detail)]}
    real_plans = {k: v for k, v in led["plans"].items() if v["mode"] == REAL}
    real_runs = {k: v for k, v in led["runs"].items() if v["mode"] == REAL}
    srcs = method_source_hashes()
    if real_plans:
        changed = any(v["method_source_sha256"] != srcs for v in real_plans.values())
    pinned = (ist or {}).get("calibration", {}).get("sha256") if ist and ist["exit_code"] == EXIT_OK else None
    run_sha = next(iter(real_runs.values()))["calibration_sha256"] if real_runs else None
    expl = (ist or {}).get("roles", {}).get(MI.EXPLORATION, {}) if ist and ist["exit_code"] == EXIT_OK else {}
    real_syms = [s for s in expl.get("series", {}) if not s.startswith(FIXTURE_PREFIX)]
    checks = [
        {"id": "intake_state_verified", "ok": bool(ist and ist["exit_code"] == EXIT_OK),
         "detail": "intake state given and passes a full verify" if ist else "no --intake-state given"},
        {"id": "real_exploration_data_imported", "ok": bool(real_syms),
         "detail": f"{len(real_syms)} real EXPLORATION series in the intake"},
        {"id": "real_plan_preregistered", "ok": bool(real_plans),
         "detail": "a REAL plan with actual regular-tier fee evidence is preregistered" if real_plans else
         "no REAL plan: needs actual regular-tier fee evidence and an eligible EXPLORATION sample"},
        {"id": "method_sources_unchanged", "ok": changed is False,
         "detail": "unknown (no REAL plan)" if changed is None else "changed since preregistration" if changed
         else "match the preregistration"},
        {"id": "real_calibration_computed", "ok": bool(real_runs), "detail": run_sha or "not computed"},
        {"id": "calibration_pinned_in_intake", "ok": bool(run_sha and pinned == run_sha),
         "detail": f"intake pin {pinned}" if pinned else "nothing pinned in the intake"},
    ]
    fixture_runs = sorted(k for k, v in led["runs"].items() if v["mode"] == FIXTURE)
    ok = all(c["ok"] for c in checks)
    S, C = os.path.abspath(intake_state) if intake_state else "<intake state>", state.dir
    nxt = []
    if not checks[1]["ok"]:
        nxt.append(f'python -m core.market_intake --state-dir "{S}" import --bundle "<EXPLORATION bundle folder>"')
    if not checks[2]["ok"]:
        nxt.append(f'python -m core.cost_calibration --state-dir "{C}" preregister --plan "<REAL plan folder>" '
                   f'--intake-state "{S}"')
    if not checks[4]["ok"]:
        nxt.append(f'python -m core.cost_calibration --state-dir "{C}" run --plan "<plan sha256>" --intake-state '
                   f'"{S}"')
    if not checks[5]["ok"]:
        nxt.append(f'python -m core.market_intake --state-dir "{S}" pin-calibration --calibration '
                   f'"{os.path.join(C, "runs", "<plan sha256>", "calibration")}"')
    return {**out, "status": "READY_FOR_PAPER_TEST_WIRING" if ok else "NOT_READY",
            "exit_code": EXIT_OK if ok else EXIT_REJECTED, "problems": [], "checks": checks,
            "plans": {k: {"mode": v["mode"], "preregistered_at": v["preregistered_at"],
                          "computed": k in led["runs"]} for k, v in sorted(led["plans"].items())},
            "fixture_runs": fixture_runs, "fixture_runs_eligible": False, "rejections": led["rejections"],
            "next": nxt}


def render_markdown(r: Dict[str, Any]) -> str:
    lines = [f"# Cost calibration readiness: {r['status']}", "", f"- Checked at {r['now']}; method "
             f"{r['method']['id']} v{r['method']['version']}."]
    if r["exit_code"] == EXIT_REFUSED:
        return "\n".join(lines + [f"- **Refused:** {p['code']}: {p['detail']}" for p in r["problems"]]) + "\n"
    lines += [f"- [{'x' if c['ok'] else ' '}] {c['id']}: {c['detail']}" for c in r["checks"]]
    lines += [f"- Fixture runs (never eligible): {len(r['fixture_runs'])}; rejections recorded: {r['rejections']}."]
    lines += ["", "Next commands:", ""] + [f"    {n}" for n in r["next"]] if r["next"] else []
    return "\n".join(lines) + "\n"


# ===================================================================================== command line
def main(argv: Optional[List[str]] = None) -> int:
    ap = MI._Parser(prog="python -m core.cost_calibration", description=__doc__.split("\n")[0])
    ap.add_argument("--state-dir", default=None, help="calibration state folder (default state/cost_calibration)")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("preregister", help="pin a plan and its inputs before computing")
    p.add_argument("--plan", required=True, help=f"folder holding {PLAN_NAME} and its fee evidence")
    p.add_argument("--intake-state", required=True)
    p = sub.add_parser("run", help="compute a preregistered plan (once)")
    p.add_argument("--plan", required=True, help="the preregistered plan's SHA-256")
    p.add_argument("--intake-state", required=True)
    p = sub.add_parser("readiness", help="machine-readable readiness for paper-test wiring (read-only)")
    p.add_argument("--intake-state", default=None)
    p.add_argument("--format", choices=("json", "md"), default="json")
    a = ap.parse_args(argv)
    if not a.cmd:
        ap.error("a command is required")
    try:
        if a.cmd == "preregister":
            out = preregister(a.plan, a.intake_state, a.state_dir)
        elif a.cmd == "run":
            out = run(a.plan, a.intake_state, a.state_dir)
        else:
            out = readiness(a.intake_state, a.state_dir)
            if a.format == "md":
                sys.stdout.flush()
                sys.stdout.buffer.write(render_markdown(out).encode("utf-8"))
                sys.stdout.flush()
                return out["exit_code"]
    except Refusal as r:
        out = {"command": a.cmd, "status": "REFUSED", "exit_code": EXIT_REFUSED, "problems": [_p(r.code, r.detail)]}
    except StoreBusy as e:
        out = {"command": a.cmd, "status": "REFUSED", "exit_code": EXIT_REFUSED, "problems": [_p("BUSY", str(e))]}
    print(json.dumps(out, indent=1, sort_keys=True))
    return out["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
