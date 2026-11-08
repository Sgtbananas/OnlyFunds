"""Shared input contract for the paper-test wiring (the evaluator paper_wire and the verifier paper_verify).

The paper-test plan, its pinned inputs and the chronology rules are checked here, the same way for both sides:
- **plan** (``PAPER_PLAN.json``): mode, protocol dates, universe and cluster map, the pinned calibration, the rules,
  power parameters, budgets and an expiry. Strict schema;
- **data**: every pair is read through the intake (``core.market_intake``), one role at a time, and must still have
  the fingerprint the plan pins;
- **costs**: per-pair half-spread and daily volatility, ``Y`` and the taker fee, read from one calibration run of
  ``core.cost_calibration`` whose record hash the plan pins;
- **chronology**: calibration data ends before the warm-up; the warm-up is exactly the approved 120 daily bars; the
  holdout starts the day after the warm-up; nothing after the holdout end is read.

**Real confirmatory access is disabled** (``REAL_CONFIRMATORY_ACCESS = False``). A REAL plan is always refused with
the gates still open. Only FIXTURE plans run: fixture symbols (``ZZ…USDT``), fixture-labelled calibration, protocol
dates inside EXPLORATION (on or before 2024-12-31), and every output labelled ineligible.

The evaluator and the verifier each build their own panel and recompute the economics independently; only this input
contract and the state reader are shared.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from core import cost_calibration as CC
from core import market_intake as MI
from core.research_engine import datasets as RD
from core.research_engine.jobs import parse_iso, sha256_bytes

APP_ROOT = MI.APP_ROOT
PLAN_SCHEMA = "of2.paper_plan.v1"
PLAN_NAME = "PAPER_PLAN.json"
FIXTURE, REAL = "FIXTURE", "REAL"
REAL_CONFIRMATORY_ACCESS = False
REAL_ACCESS_GATES = [
    "eligible unseen data: WARMUP 2027-01-01..2027-04-30 and HOLDOUT from 2027-05-01, imported after those dates",
    "actual regular-tier fee evidence and a REAL calibration pinned in the intake",
    "a locked preregistration with an external anchor for the plan, data and calibration hashes",
    "approved controls: power parameters, universe rules (exclusions, halts, delistings, cluster map), decision rule",
]
APPROVED = {"warmup_first": MI.FRESH_FIRST.isoformat(), "warmup_bars": MI.WARMUP_BARS,
            "holdout_first": MI.HOLDOUT_FIRST.isoformat()}
LABEL = ("FIXTURE INTEGRATION ONLY: fixture symbols and fixture-labelled costs. Ineligible for any profitability or "
         "performance claim, for confirmatory evidence and for promotion.")
FLAGS_FALSE = ("eligible_for_profitability_claims", "eligible_for_promotion", "confirmatory_eligible")
FAMILY = ["broad_vs_narrow", "broad_vs_baseline", "narrow_vs_baseline"]
EXIT_OK, EXIT_REJECTED, EXIT_REFUSED = 0, 2, 15
Refusal = MI.Refusal
_p, _sorted = MI._p, MI._sorted

SIGNAL = {"family": "momentum_sign", "lookback": 1, "long_only": True,
          "timing": "decided at the close of bar t-1 from bars before t; held over bar t"}
SCREEN_KEYS = {"volume_lookback_bars", "min_listing_age_bars", "min_median_quote_volume", "excluded_symbols"}
RISK_KEYS = {"gross_cap", "max_weight_per_pair", "cluster_cap", "beta_cap", "beta_lookback_bars", "beta_min_obs",
             "max_participation", "starting_capital"}


def default_state_dir() -> str:
    return os.path.join(os.environ.get("OF2_STATE_DIR") or os.path.join(APP_ROOT, "state"), "paper_wire")


def _num(v, positive=True) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and (v > 0 or not positive)


def _int(v, lo=1) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= lo


def source_hashes(files) -> Dict[str, str]:
    out = {}
    for rel in files:
        with open(os.path.join(APP_ROOT, *rel.split("/")), "rb") as f:
            out[rel] = hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()
    return out


def holdout_last(plan) -> date:
    pr = plan["protocol"]
    return date.fromisoformat(pr["holdout_first"]) + timedelta(days=pr["holdout_bars"] - 1)


def day_ms(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp()) * 1000


# ===================================================================================== the plan
def check_plan(plan: Any, now: datetime) -> List[Dict[str, str]]:
    f = PLAN_NAME
    keys = {"schema", "mode", "prepared_by", "expires_at", "protocol", "universe", "calibration", "config", "costs",
            "power", "budgets"}
    if not isinstance(plan, dict) or set(plan) != keys:
        return [_p("PLAN_SCHEMA", f"the plan must have exactly the keys {sorted(keys)} (an incomplete plan is "
                   "refused)", f)]
    P: List[Dict[str, str]] = []
    if plan["schema"] != PLAN_SCHEMA:
        P.append(_p("PLAN_SCHEMA", f"schema must be {PLAN_SCHEMA!r}", f))
    mode = plan["mode"]
    if mode not in (FIXTURE, REAL):
        P.append(_p("PLAN_SCHEMA", "mode must be FIXTURE or REAL", f))
    if mode == REAL:  # refused in this code version whatever the flag says; opening it needs a new approved batch
        P.append(_p("REAL_ACCESS_DISABLED", "real confirmatory access is disabled; open gates: "
                    + "; ".join(REAL_ACCESS_GATES), f))
    if not isinstance(plan["prepared_by"], str) or not plan["prepared_by"].strip():
        P.append(_p("PLAN_SCHEMA", "prepared_by must be named", f))
    exp = parse_iso(plan["expires_at"]) if isinstance(plan["expires_at"], str) else None
    if exp is None:
        P.append(_p("PLAN_SCHEMA", "expires_at must be an ISO time with a time zone", f))
    elif now >= exp:
        P.append(_p("PLAN_EXPIRED", f"the plan expired at {plan['expires_at']}; register a new plan", f))

    # ---- protocol and chronology
    pr = plan["protocol"]
    if not isinstance(pr, dict) or set(pr) != {"warmup_first", "warmup_bars", "holdout_first", "holdout_bars"}:
        P.append(_p("PLAN_SCHEMA", "protocol must be exactly warmup_first, warmup_bars, holdout_first, holdout_bars",
                    f))
    else:
        try:
            w0, h0 = date.fromisoformat(pr["warmup_first"]), date.fromisoformat(pr["holdout_first"])
        except (TypeError, ValueError):
            P.append(_p("PLAN_SCHEMA", "protocol dates must be dates", f))
        else:
            if pr["warmup_bars"] != MI.WARMUP_BARS:
                P.append(_p("PROTOCOL_MISMATCH", f"warmup_bars must be the approved {MI.WARMUP_BARS}", f))
            if not _int(pr["holdout_bars"]):
                P.append(_p("PLAN_SCHEMA", "holdout_bars must be a positive integer", f))
            elif h0 != w0 + timedelta(days=MI.WARMUP_BARS):
                P.append(_p("HOLDOUT_LEAKAGE", "the holdout must start the day after the 120-bar warm-up (no "
                            "overlap, no gap)", f))
            elif mode == REAL:
                got = {k: pr[k] for k in APPROVED}
                if got != APPROVED:
                    P.append(_p("PROTOCOL_MISMATCH", f"REAL protocol must be the approved {APPROVED}", f))
            elif mode == FIXTURE and holdout_last(plan) > MI.EXPLORATION_LAST:
                P.append(_p("PROTOCOL_MISMATCH", "FIXTURE protocol dates must lie in EXPLORATION (on or before "
                            f"{MI.EXPLORATION_LAST.isoformat()})", f))

    # ---- universe
    u = plan["universe"]
    if not isinstance(u, dict) or set(u) != {"symbols", "clusters", "narrow", "broad"}:
        P.append(_p("PLAN_SCHEMA", "universe must be exactly symbols, clusters, narrow, broad", f))
    else:
        syms = u["symbols"]
        if not isinstance(syms, dict) or not syms or not all(isinstance(k, str) and MI.SYMBOL_RE.fullmatch(k)
                                                             and isinstance(v, str) and MI.HEX64_RE.fullmatch(v)
                                                             for k, v in syms.items()):
            P.append(_p("PLAN_SCHEMA", "universe.symbols must map USDT pairs to intake fingerprints", f))
        else:
            if mode == FIXTURE and not all(s.startswith(CC.FIXTURE_PREFIX) for s in syms):
                P.append(_p("PLAN_SCHEMA", "FIXTURE plans use only fixture (ZZ…) symbols", f))
            cl = u["clusters"]
            if not isinstance(cl, dict) or set(cl) != set(syms) or not all(_int(v, 0) for v in cl.values()):
                P.append(_p("PLAN_SCHEMA", "universe.clusters must give a non-negative integer for every symbol", f))
        n, b = u["narrow"], u["broad"]
        if not (_int(n) and _int(b) and 5 <= n <= 10 and n < b <= 50):
            P.append(_p("PLAN_SCHEMA", "narrow must be 5-10 pairs and broad more than narrow and at most 50", f))

    # ---- calibration pin
    c = plan["calibration"]
    if not isinstance(c, dict) or set(c) != {"plan_sha256", "calibration_sha256"} or not all(
            isinstance(v, str) and MI.HEX64_RE.fullmatch(v) for v in c.values()):
        P.append(_p("PLAN_SCHEMA", "calibration must pin plan_sha256 and calibration_sha256", f))

    # ---- rules
    cfg = plan["config"]
    if not isinstance(cfg, dict) or set(cfg) != {"signal", "screen", "risk", "test"}:
        P.append(_p("PLAN_SCHEMA", "config must be exactly signal, screen, risk, test", f))
    else:
        if cfg["signal"] != SIGNAL:
            P.append(_p("PLAN_SCHEMA", f"signal must be {SIGNAL}", f))
        sc, rk, te = cfg["screen"], cfg["risk"], cfg["test"]
        if not isinstance(sc, dict) or set(sc) != SCREEN_KEYS or not (
                _int(sc["volume_lookback_bars"]) and _int(sc["min_listing_age_bars"])
                and _num(sc["min_median_quote_volume"], False) and isinstance(sc["excluded_symbols"], list)):
            P.append(_p("PLAN_SCHEMA", f"screen must be exactly {sorted(SCREEN_KEYS)}", f))
        elif max(sc["volume_lookback_bars"], sc["min_listing_age_bars"]) > MI.WARMUP_BARS:
            P.append(_p("HOLDOUT_LEAKAGE", "screen lookbacks must fit inside the 120-bar warm-up", f))
        if not isinstance(rk, dict) or set(rk) != RISK_KEYS or not all(
                _num(rk[k]) for k in RISK_KEYS) or not (_int(rk["beta_lookback_bars"]) and _int(rk["beta_min_obs"])):
            P.append(_p("PLAN_SCHEMA", f"risk must be exactly {sorted(RISK_KEYS)}, all positive", f))
        elif rk["beta_lookback_bars"] > MI.WARMUP_BARS:
            P.append(_p("HOLDOUT_LEAKAGE", "the beta lookback must fit inside the 120-bar warm-up", f))
        if not isinstance(te, dict) or set(te) != {"bootstrap", "holm_alpha", "family"} or te["family"] != FAMILY \
                or not isinstance(te["holm_alpha"], float) or not 0 < te["holm_alpha"] < 1 \
                or not isinstance(te["bootstrap"], dict) or set(te["bootstrap"]) != {"block_bars", "n_boot", "seed"} \
                or not all(_int(v, 0) for v in te["bootstrap"].values()):
            P.append(_p("PLAN_SCHEMA", f"test must be bootstrap {{block_bars, n_boot, seed}}, a float holm_alpha and "
                        f"family {FAMILY}", f))
    co = plan["costs"]
    if not isinstance(co, dict) or set(co) != {"delist_exit_multiplier", "stress_multiplier"} or not all(
            _num(v) and v >= 1 for v in co.values()):
        P.append(_p("PLAN_SCHEMA", "costs must be exactly delist_exit_multiplier and stress_multiplier, both >= 1 "
                    "(per-pair costs come from the pinned calibration)", f))
    if not isinstance(plan["power"], dict):
        P.append(_p("PLAN_SCHEMA", "power must be the explicit power parameters", f))
    bu = plan["budgets"]
    if not isinstance(bu, dict) or set(bu) != {"max_symbols", "max_cells", "max_seconds"} or not (
            _int(bu["max_symbols"]) and _int(bu["max_cells"]) and _num(bu["max_seconds"])):
        P.append(_p("PLAN_SCHEMA", "budgets must be exactly positive max_symbols, max_cells and max_seconds", f))
    elif isinstance(u, dict) and isinstance(u.get("symbols"), dict) and len(u["symbols"]) > bu["max_symbols"]:
        P.append(_p("BUDGET_EXCEEDED", f"{len(u['symbols'])} symbols > max_symbols {bu['max_symbols']}", f))
    return _sorted(P)


# ===================================================================================== pinned inputs
def check_inputs(plan: Dict[str, Any], intake_state: str, calibration_state: str) -> Tuple[List[Dict[str, str]],
                                                                                           Dict[str, Any]]:
    """Fingerprints and the calibration pin, re-checked now. Returns (problems, per-pair costs)."""
    P: List[Dict[str, str]] = []
    iled = MI.IntakeState(intake_state).ledger()
    role = MI.EXPLORATION   # FIXTURE plans only; WARMUP / HOLDOUT need real access, which is disabled
    for sym, fp in sorted(plan["universe"]["symbols"].items()):
        s = iled["series"].get((role, sym))
        if s is None:
            P.append(_p("INPUT_MISSING", f"{sym} has no {role} series in the intake", sym))
        elif s["fingerprint"] != fp:
            P.append(_p("INPUT_MISMATCH", f"{sym}: the intake series changed since the plan pinned it", sym))
    cled = CC.CalibrationState(calibration_state).ledger()
    pin = plan["calibration"]
    run = cled["runs"].get(pin["plan_sha256"])
    costs: Dict[str, Any] = {}
    if run is None:
        P.append(_p("INPUT_MISSING", "the pinned calibration run does not exist in the calibration state"))
        return _sorted(P), costs
    if run["calibration_sha256"] != pin["calibration_sha256"]:
        P.append(_p("INPUT_MISMATCH", "the calibration record hash differs from the plan's pin"))
        return _sorted(P), costs
    if plan["mode"] == FIXTURE and run["mode"] != CC.FIXTURE:
        P.append(_p("PLAN_SCHEMA", "a FIXTURE plan must use a FIXTURE calibration"))
    path = os.path.join(CalibrationPaths.run_dir(calibration_state, pin["plan_sha256"]), "calibration",
                        MI.CALIBRATION_NAME)
    raw = MI._read_regular(path, MI.MAX_CALIBRATION_BYTES)
    if sha256_bytes(raw) != pin["calibration_sha256"]:
        P.append(_p("INPUT_MISMATCH", "the calibration record on disk differs from its pinned hash"))
        return _sorted(P), costs
    rec = json.loads(raw.decode("utf-8"))
    comp = rec["components"]
    hs, sl = comp["spread"]["parameters"], comp["slippage"]["parameters"]
    missing = [s for s in plan["universe"]["symbols"] if s not in hs or f"{s}.sigma_daily" not in sl]
    if missing:
        P.append(_p("INPUT_MISSING", f"the calibration has no per-pair costs for {', '.join(sorted(missing))}"))
    cal_end = date.fromisoformat(comp["spread"]["data_window"][1])
    if cal_end >= date.fromisoformat(plan["protocol"]["warmup_first"]):
        P.append(_p("HOLDOUT_LEAKAGE", f"calibration data ends {cal_end.isoformat()}, not before the warm-up starts "
                    f"{plan['protocol']['warmup_first']}"))
    costs = {"model": "per_pair_calibrated: fee + half_spread[pair] + Y * sigma_daily[pair] * sqrt(trade / ADV_t)",
             "fee_per_side": comp["fee"]["parameters"]["taker_per_side"], "impact_y": sl["Y"],
             "half_spread": {s: hs[s] for s in sorted(plan["universe"]["symbols"]) if s in hs},
             "sigma_daily": {s: sl[f"{s}.sigma_daily"] for s in sorted(plan["universe"]["symbols"])
                             if f"{s}.sigma_daily" in sl},
             "status": {k: v["status"] for k, v in comp.items()},
             "calibration_sha256": pin["calibration_sha256"], **plan["costs"]}
    return _sorted(P), costs


class CalibrationPaths:
    @staticmethod
    def run_dir(calibration_state: str, plan_sha: str) -> str:
        return CC.CalibrationState(calibration_state).run_dir(plan_sha)


def load_rows(plan: Dict[str, Any], intake_state: str, through: date) -> Dict[str, List[Dict[str, Any]]]:
    """Each pinned pair's bars from the warm-up start through ``through`` (never later), read via the intake with one
    verified reader for this call: each series is re-hashed as it is read and the ledger is re-verified at the end."""
    reader = MI.IntakeState(intake_state).reader()
    lo, hi = day_ms(date.fromisoformat(plan["protocol"]["warmup_first"])), day_ms(through)
    out = {}
    for sym, fp in sorted(plan["universe"]["symbols"].items()):
        s = reader.read_series(MI.EXPLORATION, sym)
        if s["fingerprint"] != fp:
            raise Refusal("INPUT_MISMATCH", f"{sym}: the intake series changed while reading")
        out[sym] = [r for r in RD.csv_to_rows(s["csv"]) if lo <= r["created_at"] <= hi]
    reader.confirm()
    return out


def coverage_problems(plan, rows, through: date) -> List[Dict[str, str]]:
    """Insufficient bars: the pinned data must cover the warm-up start and reach ``through``."""
    P = []
    firsts = [r[0]["created_at"] for r in rows.values() if r]
    lasts = [r[-1]["created_at"] for r in rows.values() if r]
    if not firsts or min(firsts) > day_ms(date.fromisoformat(plan["protocol"]["warmup_first"])):
        P.append(_p("INSUFFICIENT_BARS", "no pinned pair has a bar on the warm-up start date"))
    if not lasts or max(lasts) < day_ms(through):
        P.append(_p("INSUFFICIENT_BARS", f"the pinned data ends before {through.isoformat()}"))
    return P


# ===================================================================================== state (read side shared)
class PaperState:
    def __init__(self, state_dir: Optional[str] = None):
        self.dir = MI._check_state_dir(state_dir or default_state_dir())
        self.journal_path = os.path.join(self.dir, "journal.jsonl")
        self.lock_path = os.path.join(self.dir, "paper.lock")

    def plan_dir(self, sha):
        return os.path.join(self.dir, "plans", sha)

    def eval_dir(self, sha):
        return os.path.join(self.dir, "evaluations", sha)

    def journal(self) -> List[Dict[str, Any]]:
        return CC.CalibrationState.journal(self)

    _append = CC.CalibrationState._append
    _put = MI.IntakeState._put

    def ledger(self) -> Dict[str, Any]:
        """Replay the journal and re-check every committed file's hash. Raises Refusal on any problem."""
        plans, evals, rejections = {}, {}, 0
        for n, e in enumerate(self.journal(), 1):
            kind = e.get("event")
            try:
                if kind == "REGISTERED":
                    d = self.plan_dir(e["plan_sha256"])
                    if sha256_bytes(MI._read_regular(os.path.join(d, PLAN_NAME), MI.MAX_CALIBRATION_BYTES)) != \
                            e["plan_sha256"]:
                        raise ValueError("plan copy")
                    raw = MI._read_regular(os.path.join(d, "registration.json"), MI.MAX_MANIFEST_BYTES)
                    if sha256_bytes(raw) != e["registration_sha256"]:
                        raise ValueError("registration")
                    plans[e["plan_sha256"]] = json.loads(raw.decode("utf-8"))
                elif kind == "EVALUATED":
                    d = self.eval_dir(e["plan_sha256"])
                    files = {}
                    for name, sha in e["files"].items():
                        raw = MI._read_regular(os.path.join(d, name), MI.MAX_MANIFEST_BYTES)
                        if sha256_bytes(raw) != sha:
                            raise ValueError(name)
                        files[name] = json.loads(raw.decode("utf-8"))
                    evals[e["plan_sha256"]] = files
                elif kind == "REJECTED":
                    p = os.path.join(self.dir, "rejections", e["rejection_sha256"] + ".json")
                    if sha256_bytes(MI._read_regular(p, MI.MAX_CALIBRATION_BYTES)) != e["rejection_sha256"]:
                        raise ValueError("rejection record")
                    rejections += 1
                else:
                    raise ValueError(f"unknown event {kind!r}")
            except (OSError, ValueError, KeyError, TypeError) as ex:
                raise Refusal("STATE_INTEGRITY", f"journal line {n} ({kind}) failed its check ({ex})")
        return {"plans": plans, "evaluations": evals, "rejections": rejections}

    def reject(self, command, input_sha, problems, now) -> Dict[str, Any]:
        data = MI._json_bytes({"schema": "of2.paper_wire_state.v1", "kind": f"{command}_rejection",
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


def read_plan_folder(folder: str) -> Tuple[Optional[bytes], Any, List[Dict[str, str]]]:
    folder = os.path.abspath(folder)
    if MI._is_link(folder) or not os.path.isdir(folder):
        return None, None, [_p("UNSAFE_PATH", "the plan folder must be a real folder")]
    P = [x for x in MI._scan_bundle(folder, {PLAN_NAME}) if x["code"] != "MISSING_FILE"]
    try:
        raw = MI._read_regular(os.path.join(folder, PLAN_NAME), MI.MAX_CALIBRATION_BYTES)
        return raw, MI._strict_json(raw), P
    except (OSError, ValueError, UnicodeDecodeError) as e:
        return None, None, P + [_p("PLAN_SCHEMA", f"{PLAN_NAME} unreadable or not strict JSON ({e})", PLAN_NAME)]

