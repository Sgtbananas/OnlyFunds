"""Paper-test evaluator (fixture-only integration): intake data, pinned per-pair costs, one logical evaluation.

**Commands** (no LLM, no network, nothing scheduled):
- ``register --plan <folder> --intake-state S --calibration-state C``: validates the plan (``core.paper_contract``),
  re-checks every pinned input, checks power, budgets and chronology, then computes the point-in-time screen from the
  **warm-up bars only** and fixes both arms. Writes ``plans/<plan sha256>/`` once; an identical repeat writes
  nothing.
- ``evaluate --plan <plan sha256> --intake-state S --calibration-state C``: re-checks the registration, the plan's
  expiry, the method sources, the data fingerprints and the calibration pin, then simulates both arms over the
  holdout with **per-pair costs** and writes the single evaluation (``evaluations/<plan sha256>/``) once. A repeat
  returns ``ALREADY_EVALUATED`` and writes nothing; an interrupted evaluation completes on retry with byte-identical
  files.
- ``status``: registered plans and evaluations (read-only).

**Rules reused unchanged from the synthetic comparison harness:** the point-in-time screen, the arm choice and the
decision rule (signal, slots, cluster and beta caps, participation cap), the drawdown measure and the paired block
bootstrap and Holm procedure. The harness itself is not modified and its synthetic protocol and artifacts are
untouched.

**Per-pair cost model** (from the pinned calibration): the cost of a side for pair *j* at bar *t* is
``fee + half_spread[j] + Y * sigma_daily[j] * sqrt(trade notional / ADV_t[j])``, with ``ADV_t`` the trailing median
quote volume from bars before *t*. Delisting exits cost ``delist_exit_multiplier`` times as much, and the stress run
multiplies every cost by ``stress_multiplier``.

**Real confirmatory access is disabled.** REAL plans are refused by the contract with the open gates listed.

Exit codes: 0 done or already done; 2 rejected; 15 refused (state integrity, changed method source, unsafe folder,
lock busy, usage).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np

from core import paper_contract as PC
from core import universe_comparison as U
from core.research_engine.jobs import StoreBusy, held_lock, iso, sha256_bytes, utcnow

SOURCES = ("core/paper_wire.py", "core/paper_contract.py", "core/universe_comparison.py", "core/market_intake.py",
           "core/cost_calibration.py", "core/research_engine/datasets.py", "core/research_engine/jobs.py",
           "core/stats/bootstrap.py", "core/stats/multiple.py", "core/stats/power.py")
DAY_MS = 86_400_000
EXIT_OK, EXIT_REJECTED, EXIT_REFUSED = PC.EXIT_OK, PC.EXIT_REJECTED, PC.EXIT_REFUSED
_p, _sorted, Refusal = PC._p, PC._sorted, PC.Refusal


# ===================================================================================== panel and costs
def build_panel(plan: Dict[str, Any], rows: Dict[str, List[Dict[str, Any]]], through: date) -> U.Panel:
    w0 = date.fromisoformat(plan["protocol"]["warmup_first"])
    n = (through - w0).days + 1
    syms = sorted(plan["universe"]["symbols"])
    close, qvol = np.full((n, len(syms)), np.nan), np.full((n, len(syms)), np.nan)
    base = PC.day_ms(w0)
    for j, s in enumerate(syms):
        for r in rows[s]:
            g = (r["created_at"] - base) // DAY_MS
            close[g, j], qvol[g, j] = r["close"], r["close"] * r["volume"]
    return U.Panel(syms, [plan["universe"]["clusters"][s] for s in syms], close, qvol, base, DAY_MS)


def cost_arrays(panel: U.Panel, costs: Dict[str, Any]) -> Dict[str, Any]:
    return {"fee": float(costs["fee_per_side"]), "y": float(costs["impact_y"]),
            "hs": np.array([costs["half_spread"][s] for s in panel.symbols], dtype=float),
            "sig": np.array([costs["sigma_daily"][s] for s in panel.symbols], dtype=float),
            "delist": float(costs["delist_exit_multiplier"])}


def side_cost(trade: np.ndarray, equity: float, adv: np.ndarray, cols: np.ndarray, ca: Dict[str, Any]) -> np.ndarray:
    """Per-pair cost per unit traded: fee + half_spread[j] + Y * sigma[j] * sqrt(notional / ADV_t[j])."""
    with np.errstate(divide="ignore", invalid="ignore"):
        part = np.where(adv > 0, trade * equity / np.where(adv > 0, adv, 1.0), 1.0)
    return ca["fee"] + ca["hs"][cols] + ca["y"] * ca["sig"][cols] * np.sqrt(part)


def simulate(panel: U.Panel, symbols: List[str], start: int, end: int, cfg: Dict[str, Any], ca: Dict[str, Any],
             mult: float = 1.0, record_held: bool = False) -> Dict[str, Any]:
    """The harness's arm simulation (same decisions, caps, delisting exits and final close-out) with per-pair costs.
    ``record_held`` also returns, per bar, the panel columns held (for the independent-positions diagnostic); the
    simulation itself is the same either way."""
    members = np.array([panel.symbols.index(s) for s in symbols])
    risk = cfg["risk"]
    m = members.size
    h, active = np.zeros(m), np.ones(m, dtype=bool)
    equity = float(risk["starting_capital"])
    keys = ("net", "gross", "cost", "exposure", "positions", "max_cluster", "agg_beta", "turnover")
    rows: Dict[str, list] = {k: [] for k in keys}
    forced, clips, held = 0, 0, []
    clusters = panel.clusters[members]
    for t in range(start, end):
        d = U.decide(panel.upto(t), members, active, cfg)
        w, adv = d["weights"].copy(), d["adv"]
        gone = active & ~np.isfinite(panel.close[t, members])
        w[gone] = 0.0
        active &= ~gone
        cap = np.where(adv > 0, risk["max_participation"] * adv / equity, 0.0)
        limit = (w - h > cap) & ~gone
        clips += int(limit.sum())
        w = np.where(limit, h + cap, w)
        trade = np.abs(w - h)
        side = side_cost(trade, equity, adv, members, ca)
        side = np.where(gone, side * ca["delist"], side)
        per = trade * side * mult
        r = np.where(w > 0, np.nan_to_num(panel.ret[t, members]), 0.0)
        gross, c = U.fsum(w * r), U.fsum(per)
        drift = w * (1.0 + r)
        if t == end - 1:
            hx = drift / max(1.0 + gross - c, 1e-12)
            c += U.fsum(hx * side_cost(hx, equity, adv, members, ca) * mult)
        net = gross - c
        forced += int((gone & (h > 0)).sum())
        rows["net"].append(net)
        rows["gross"].append(gross)
        rows["cost"].append(c)
        rows["exposure"].append(U.fsum(w))
        rows["positions"].append(int((w > 0).sum()))
        rows["max_cluster"].append(max(U.fsum(w[clusters == k]) for k in np.unique(clusters)))
        rows["agg_beta"].append(U.fsum(w * np.maximum(d["beta"], 0.0)))
        rows["turnover"].append(U.fsum(trade))
        if record_held:
            held.append([int(c) for c in members[w > 0]])
        equity *= 1.0 + net
        h = drift / max(1.0 + net, 1e-12)
    out = {k: np.array(v, dtype=float) for k, v in rows.items()}
    out.update(forced_exits=forced, participation_clips=clips)
    if record_held:
        out["held"] = held
    return out


def baseline(panel: U.Panel, symbols: List[str], start: int, end: int, cfg: Dict[str, Any],
             ca: Dict[str, Any]) -> np.ndarray:
    """Equal-weight buy and hold of the arm's universe with the same per-pair costs."""
    members = np.array([panel.symbols.index(s) for s in symbols])
    lb = cfg["screen"]["volume_lookback_bars"]
    equity = float(cfg["risk"]["starting_capital"])
    h, active, out = np.zeros(members.size), np.ones(members.size, dtype=bool), []
    for t in range(start, end):
        adv = U.trailing_median(panel.upto(t).qvol[max(0, t - lb):t, members])
        w = np.full(members.size, 1.0 / members.size) if t == start else h.copy()
        gone = active & ~np.isfinite(panel.close[t, members])
        w[gone] = 0.0
        active &= ~gone
        trade = np.abs(w - h)
        side = side_cost(trade, equity, adv, members, ca)
        c = U.fsum(trade * np.where(gone, side * ca["delist"], side))
        r = np.where(w > 0, np.nan_to_num(panel.ret[t, members]), 0.0)
        gross = U.fsum(w * r)
        drift = w * (1.0 + r)
        if t == end - 1:
            hx = drift / max(1.0 + gross - c, 1e-12)
            c += U.fsum(hx * side_cost(hx, equity, adv, members, ca))
        net = gross - c
        out.append(net)
        equity *= 1.0 + net
        h = drift / max(1.0 + net, 1e-12)
    return np.array(out)


def arm_outcome(panel, plan, reg, arm, ca, start, end) -> Dict[str, Any]:
    cfg = plan["config"]
    syms = reg["arms"][arm]["symbols"]
    sim = simulate(panel, syms, start, end, cfg, ca)
    stress = simulate(panel, syms, start, end, cfg, ca, mult=plan["costs"]["stress_multiplier"])
    base = baseline(panel, syms, start, end, cfg, ca)
    net = sim["net"]
    series = {"open_ms": [panel.open_ms(g) for g in range(start, end)], "net": net.tolist(),
              "gross": sim["gross"].tolist(), "cost": sim["cost"].tolist(), "net_stress": stress["net"].tolist(),
              "baseline": base.tolist(), "exposure": sim["exposure"].tolist(),
              "positions": sim["positions"].tolist(), "max_cluster": sim["max_cluster"].tolist(),
              "agg_beta": sim["agg_beta"].tolist(), "turnover": sim["turnover"].tolist()}
    metrics = {"n_bars": int(net.size), "total_net_return": float(np.prod(1.0 + net) - 1.0),
               "mean_net": U.fsum(net) / net.size, "sd_net": float(np.std(net, ddof=1)),
               "max_drawdown": U.max_drawdown(net), "total_cost": U.fsum(sim["cost"]),
               "forced_delisting_exits": sim["forced_exits"], "participation_clips": sim["participation_clips"],
               "baseline_total_return": float(np.prod(1.0 + base) - 1.0),
               "stress_total_net_return": float(np.prod(1.0 + stress["net"]) - 1.0)}
    return {"schema": "of2.paper_arm.v1", "arm": arm, "symbols": syms, "series": series, "metrics": metrics,
            "series_sha256": sha256_bytes(json.dumps(series, sort_keys=True).encode())}


def _row(bt) -> Dict[str, float]:
    return {"mean": bt.estimate, "ci_low": bt.ci_low, "ci_high": bt.ci_high, "p_one_sided_le_0": bt.p_one_sided_le_0}


def paired(plan, outcomes, label_key) -> Dict[str, Any]:
    b, te = plan["config"]["test"]["bootstrap"], plan["config"]["test"]
    sn, sb = outcomes["narrow"]["series"], outcomes["broad"]["series"]
    diff = np.array(sb["net"]) - np.array(sn["net"])
    up, down = U._boot(diff, b), U._boot(-diff, b)
    p_two = min(1.0, 2.0 * min(up.p_one_sided_le_0, down.p_one_sided_le_0))
    stress = U._boot(np.array(sb["net_stress"]) - np.array(sn["net_stress"]), b)
    pvals, vs = {"broad_vs_narrow": p_two}, {}
    for arm in U.ARMS:
        s = outcomes[arm]["series"]
        bt = U._boot(np.array(s["net"]) - np.array(s["baseline"]), b)
        vs[arm] = _row(bt)
        pvals[f"{arm}_vs_baseline"] = bt.p_one_sided_le_0
    holm = U.SM.holm_decisions(f"paper test {label_key}", pvals, te["holm_alpha"])
    detected = holm.rejected["broad_vs_narrow"] and (up.ci_low > 0 or up.ci_high < 0)
    label = ("FIXTURE_NO_DIFFERENCE" if not detected else
             "FIXTURE_DIFFERENCE_BROAD_AHEAD" if up.estimate > 0 else "FIXTURE_DIFFERENCE_NARROW_AHEAD")
    return {"label": label, "paired": {"n_bars": int(diff.size), **_row(up), "p_two_sided": p_two,
                                       "holm_adjusted_p": holm.adjusted["broad_vs_narrow"],
                                       "sd_per_bar": float(np.std(diff, ddof=1)), "stress_2x_costs": _row(stress)},
            "vs_baseline": vs, "holm_adjusted": dict(sorted(holm.adjusted.items()))}


# ===================================================================================== commands
def register(plan_folder: str, intake_state: str, calibration_state: str, state_dir: Optional[str] = None,
             now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or utcnow()
    st = PC.PaperState(state_dir)
    with held_lock(st.lock_path):
        led = st.ledger()
        raw, plan, P = PC.read_plan_folder(plan_folder)
        psha = sha256_bytes(raw) if raw is not None else None
        base = {"command": "register", "now": iso(now)}
        if psha in led["plans"]:
            return {**base, "status": "ALREADY_REGISTERED", "exit_code": EXIT_OK, "plan_sha256": psha, "problems": []}
        if plan is not None:
            P += PC.check_plan(plan, now)
        mh = None
        if not P:
            try:
                mh = U.planned_min_holdout(plan["power"])
            except U.PlanInvalid as e:
                P.append(_p("PLAN_SCHEMA", f"power parameters: {e}"))
            else:
                if plan["protocol"]["holdout_bars"] < mh["min_holdout_bars"]:
                    P.append(_p("UNDERPOWERED", f"holdout_bars {plan['protocol']['holdout_bars']} < the planned minimum "
                                f"{mh['min_holdout_bars']}"))
        costs: Dict[str, Any] = {}
        if not P:
            ip, costs = PC.check_inputs(plan, intake_state, calibration_state)
            P += ip
        scr = arms = None
        if not P:
            cells = len(plan["universe"]["symbols"]) * (PC.MI.WARMUP_BARS + plan["protocol"]["holdout_bars"])
            if cells > plan["budgets"]["max_cells"]:
                P.append(_p("BUDGET_EXCEEDED", f"{cells} panel cells > max_cells {plan['budgets']['max_cells']}"))
        if not P:
            w_last = date.fromisoformat(plan["protocol"]["holdout_first"]) - timedelta(days=1)
            rows = PC.load_rows(plan, intake_state, w_last)          # warm-up bars only: the holdout is not read
            P += PC.coverage_problems(plan, rows, w_last)
            if not P:
                panel = build_panel(plan, rows, w_last)
                scr = U.screen(panel.upto(PC.MI.WARMUP_BARS), plan["config"])
                try:
                    arms = U.choose_arms(scr, plan["universe"]["narrow"], plan["universe"]["broad"])
                except U.PlanInvalid as e:
                    P.append(_p("INSUFFICIENT_PAIRS", str(e)))
        if P:
            return {**base, **st.reject("register", psha, _sorted(P), now)}
        reg = {"schema": "of2.paper_registration.v1", "plan_sha256": psha, "plan": plan, "mode": plan["mode"],
               "source_sha256": PC.source_hashes(SOURCES), "costs": costs, "screen": scr, "arms": arms,
               "power": mh, "protocol": {**plan["protocol"], "holdout_last": PC.holdout_last(plan).isoformat()},
               "label": PC.LABEL, **{k: False for k in PC.FLAGS_FALSE}, "registered_at": iso(now)}
        d = st.plan_dir(psha)
        st._put(os.path.join(d, PC.PLAN_NAME), raw)
        rpath = os.path.join(d, "registration.json")
        rb = PC.MI._read_regular(rpath, PC.MI.MAX_MANIFEST_BYTES) if os.path.lexists(rpath) else PC.MI._json_bytes(reg)
        st._put(rpath, rb)
        st._append("REGISTERED", now, plan_sha256=psha, registration_sha256=sha256_bytes(rb), mode=plan["mode"])
        return {**base, "status": "REGISTERED", "exit_code": EXIT_OK, "plan_sha256": psha, "arms": arms,
                "min_holdout_bars": mh["min_holdout_bars"], "problems": []}


def evaluate(plan_sha: str, intake_state: str, calibration_state: str, state_dir: Optional[str] = None,
             now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or utcnow()
    st = PC.PaperState(state_dir)
    with held_lock(st.lock_path):
        led = st.ledger()
        base = {"command": "evaluate", "plan_sha256": plan_sha, "now": iso(now)}
        if plan_sha in led["evaluations"]:
            ev = led["evaluations"][plan_sha]["evaluation.json"]
            return {**base, "status": "ALREADY_EVALUATED", "exit_code": EXIT_OK, "label": ev["label"], "problems": []}
        reg = led["plans"].get(plan_sha)
        if reg is None:
            return {**base, **st.reject("evaluate", plan_sha, [_p("NOT_REGISTERED", "no registered plan has this "
                                                                  "SHA-256")], now)}
        if PC.source_hashes(SOURCES) != reg["source_sha256"]:
            raise Refusal("METHOD_SOURCE_CHANGED", "the evaluator's source files differ from the registration")
        plan = reg["plan"]
        P = PC.check_plan(plan, now)
        if not P:
            ip, costs = PC.check_inputs(plan, intake_state, calibration_state)
            P += ip
            if not ip and costs != reg["costs"]:
                P.append(_p("INPUT_MISMATCH", "the per-pair costs differ from the registration"))
        if not P:
            rows = PC.load_rows(plan, intake_state, PC.holdout_last(plan))
            P += PC.coverage_problems(plan, rows, PC.holdout_last(plan))
        if P:
            return {**base, **st.reject("evaluate", plan_sha, _sorted(P), now)}
        t0 = time.monotonic()
        panel = build_panel(plan, rows, PC.holdout_last(plan))
        start, end = PC.MI.WARMUP_BARS, PC.MI.WARMUP_BARS + plan["protocol"]["holdout_bars"]
        if U.screen(panel.upto(start), plan["config"]) != reg["screen"]:
            P.append(_p("SCREEN_MISMATCH", "the warm-up screen no longer reproduces the registered one"))
        outcomes = {}
        ca = cost_arrays(panel, reg["costs"])
        for arm in U.ARMS:
            if P:
                break
            outcomes[arm] = arm_outcome(panel, plan, reg, arm, ca, start, end)
            if not np.std(outcomes[arm]["series"]["net"]) > 0:
                P.append(_p("NO_EXPOSURE", f"the {arm} arm never held a position in the holdout"))
            if time.monotonic() - t0 > plan["budgets"]["max_seconds"]:
                P.append(_p("BUDGET_EXCEEDED", f"more than max_seconds {plan['budgets']['max_seconds']}"))
        if P:
            return {**base, **st.reject("evaluate", plan_sha, _sorted(P), now)}
        stats = paired(plan, outcomes, plan_sha[:16])
        ev = {"schema": "of2.paper_evaluation.v1", "plan_sha256": plan_sha, "mode": plan["mode"],
              "registration_sha256": next(e["registration_sha256"] for e in st.journal()
                                          if e["event"] == "REGISTERED" and e["plan_sha256"] == plan_sha),
              "window": {"start_index": start, "end_index": end, "first_open_ms": panel.open_ms(start),
                         "last_open_ms": panel.open_ms(end - 1)},
              "costs": {"model": reg["costs"]["model"], "calibration_sha256": reg["costs"]["calibration_sha256"],
                        "status": reg["costs"]["status"]},
              "arms": {a: {"symbols": outcomes[a]["symbols"], "series_sha256": outcomes[a]["series_sha256"],
                           "metrics": outcomes[a]["metrics"]} for a in U.ARMS},
              **stats, "evidence": PC.LABEL, **{k: False for k in PC.FLAGS_FALSE}}
        files = {"narrow.json": PC.MI._json_bytes(outcomes["narrow"]), "broad.json": PC.MI._json_bytes(outcomes["broad"]),
                 "evaluation.json": PC.MI._json_bytes(ev)}
        d = st.eval_dir(plan_sha)
        for name, data in sorted(files.items()):
            st._put(os.path.join(d, name), data)
        st._append("EVALUATED", now, plan_sha256=plan_sha, files={k: sha256_bytes(v) for k, v in sorted(files.items())},
                   label=ev["label"])
        return {**base, "status": "EVALUATED", "exit_code": EXIT_OK, "label": ev["label"],
                "paired": ev["paired"], "problems": []}


def status(state_dir: Optional[str] = None, now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or utcnow()
    st = PC.PaperState(state_dir)
    out = {"command": "status", "now": iso(now), "state_dir": st.dir,
           "real_confirmatory_access": PC.REAL_CONFIRMATORY_ACCESS, "real_access_gates": PC.REAL_ACCESS_GATES}
    try:
        led = st.ledger()
    except Refusal as r:
        return {**out, "status": "INTEGRITY_FAILURE", "exit_code": EXIT_REFUSED, "problems": [_p(r.code, r.detail)]}
    return {**out, "status": "OK", "exit_code": EXIT_OK, "problems": [],
            "plans": {k: {"mode": v["mode"], "registered_at": v["registered_at"],
                          "expires_at": v["plan"]["expires_at"], "evaluated": k in led["evaluations"],
                          "label": led["evaluations"][k]["evaluation.json"]["label"] if k in led["evaluations"]
                          else None} for k, v in sorted(led["plans"].items())},
            "rejections": led["rejections"]}


def main(argv: Optional[List[str]] = None) -> int:
    ap = PC.MI._Parser(prog="python -m core.paper_wire", description=__doc__.split("\n")[0])
    ap.add_argument("--state-dir", default=None, help="paper-test state folder (default state/paper_wire)")
    sub = ap.add_subparsers(dest="cmd")
    for name, h, arg in (("register", "register a plan (once)", "folder holding PAPER_PLAN.json"),
                         ("evaluate", "evaluate a registered plan (once)", "the registered plan's SHA-256")):
        p = sub.add_parser(name, help=h)
        p.add_argument("--plan", required=True, help=arg)
        p.add_argument("--intake-state", required=True)
        p.add_argument("--calibration-state", required=True)
    sub.add_parser("status", help="registered plans and evaluations (read-only)")
    a = ap.parse_args(argv)
    if not a.cmd:
        ap.error("a command is required")
    try:
        if a.cmd == "register":
            out = register(a.plan, a.intake_state, a.calibration_state, a.state_dir)
        elif a.cmd == "evaluate":
            out = evaluate(a.plan, a.intake_state, a.calibration_state, a.state_dir)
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
