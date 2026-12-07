"""Independent, read-only verifier for a paper-test evaluation (fixture-only integration).

**What it checks:** one registered and evaluated paper-test plan. Every number is recomputed from the pinned inputs;
recorded values are claims to check, never inputs. **It writes nothing.**

**Independence:** it does not import the evaluator or the comparison harness, nor the RL2 statistics package. It
reuses the synthetic comparison verifier's second implementation of the rules and statistics (screen, decisions,
circular block bootstrap, Holm, power) and adds its own per-pair cost path and buy-and-hold baseline. Only the input
contract (``core.paper_contract``: plan schema, pinned-input checks, chronology rules, the state reader) is shared.

**Checks** (all recorded; any failure rejects):
``state`` (journal chain and file hashes; failure refuses), ``plan_hash`` (and the external anchor when given),
``labels`` (fixture, ineligible, real access disabled), ``plan_contract`` (valid at registration, evaluated before
expiry, registered before evaluated), ``inputs_unchanged`` (fingerprints and calibration pin now equal the
registration), ``power``, ``screen`` (recomputed from the warm-up bars only; arms are prefixes of the ranking),
``window``, ``arm_narrow`` / ``arm_broad`` (series and metrics re-simulated with per-pair costs), ``costs`` (every
traded bar costs more than zero; net = gross - cost) and ``paired`` (bootstrap, Holm and label).

Command line (manual; read-only):

    python -m core.paper_verify --state-dir P verify --plan SHA --intake-state S --calibration-state C [--expect-plan-sha256 HEX]

Exit codes: 0 verified; 2 rejected (mismatch); 15 refused (state integrity, unsafe folder, usage).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core import comparison_verifier as CV
from core import paper_contract as PC
from core.research_engine.jobs import iso, parse_iso, sha256_bytes, utcnow

EXIT_OK, EXIT_REJECTED, EXIT_REFUSED = PC.EXIT_OK, PC.EXIT_REJECTED, PC.EXIT_REFUSED
ARMS = ("narrow", "broad")
DAY_MS = 86_400_000


def _panel(plan, rows, through: date) -> Dict[str, Any]:
    w0 = date.fromisoformat(plan["protocol"]["warmup_first"])
    n = (through - w0).days + 1
    syms = sorted(plan["universe"]["symbols"])
    close, qvol = np.full((n, len(syms)), np.nan), np.full((n, len(syms)), np.nan)
    base = PC.day_ms(w0)
    for j, s in enumerate(syms):
        for r in rows[s]:
            g = (r["created_at"] - base) // DAY_MS
            if not 0 <= g < n:
                raise CV.ValidationFailure(f"{s}: a bar outside the plan window was served")
            close[g, j], qvol[g, j] = r["close"], r["close"] * r["volume"]
    p = CV.derive(close, qvol)
    p.update(symbols=syms, clusters=np.array([plan["universe"]["clusters"][s] for s in syms]), base_ms=base)
    return p


def _cost(trade, equity, adv, cols, c) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        part = np.where(adv > 0, trade * equity / np.where(adv > 0, adv, 1.0), 1.0)
    return c["fee"] + c["hs"][cols] + c["y"] * c["sig"][cols] * np.sqrt(part)


def _path(p, cols, tg, start, end, risk, c, mult) -> Dict[str, Any]:
    clusters = p["clusters"][cols]
    h, equity = np.zeros(cols.size), float(risk["starting_capital"])
    s = {k: [] for k in ("net", "gross", "cost", "exposure", "positions", "max_cluster", "agg_beta", "turnover")}
    forced = clips = free = 0
    for i, t in enumerate(range(start, end)):
        w, adv, gone = tg[i]["w"].copy(), tg[i]["adv"], tg[i]["gone"]
        w[gone] = 0.0
        cap = np.where(adv > 0, risk["max_participation"] * adv / equity, 0.0)
        lim = (w - h > cap) & ~gone
        clips += int(lim.sum())
        w = np.where(lim, h + cap, w)
        trade = np.abs(w - h)
        per = trade * _cost(trade, equity, adv, cols, c) * np.where(gone, c["delist"], 1.0) * mult
        r = np.where(w > 0, np.nan_to_num(p["ret"][t, cols]), 0.0)
        gross, cost = CV.fsum(w * r), CV.fsum(per)
        drift = w * (1.0 + r)
        if t == end - 1:
            hx = drift / max(1.0 + gross - cost, 1e-12)
            cost += CV.fsum(hx * _cost(hx, equity, adv, cols, c) * mult)
        free += int(CV.fsum(trade) > 0 and not cost > 0)
        net = gross - cost
        forced += int((gone & (h > 0)).sum())
        for k, v in (("net", net), ("gross", gross), ("cost", cost), ("exposure", CV.fsum(w)),
                     ("positions", int((w > 0).sum())),
                     ("max_cluster", max(CV.fsum(w[clusters == k]) for k in sorted(set(clusters.tolist())))),
                     ("agg_beta", CV.fsum(w * np.maximum(tg[i]["beta"], 0.0))), ("turnover", CV.fsum(trade))):
            s[k].append(v)
        equity *= 1.0 + net
        h = drift / max(1.0 + net, 1e-12)
    out = {k: np.array(v, dtype=float) for k, v in s.items()}
    out.update(forced=forced, clips=clips, free=free)
    return out


def _baseline(p, cols, tg, start, end, risk, c) -> np.ndarray:
    h, equity, out = np.zeros(cols.size), float(risk["starting_capital"]), []
    for i, t in enumerate(range(start, end)):
        adv, gone = tg[i]["adv"], tg[i]["gone"]
        w = np.full(cols.size, 1.0 / cols.size) if i == 0 else h.copy()
        w[gone] = 0.0
        trade = np.abs(w - h)
        cost = CV.fsum(trade * _cost(trade, equity, adv, cols, c) * np.where(gone, c["delist"], 1.0))
        r = np.where(w > 0, np.nan_to_num(p["ret"][t, cols]), 0.0)
        gross = CV.fsum(w * r)
        drift = w * (1.0 + r)
        if t == end - 1:
            hx = drift / max(1.0 + gross - cost, 1e-12)
            cost += CV.fsum(hx * _cost(hx, equity, adv, cols, c))
        net = gross - cost
        out.append(net)
        equity *= 1.0 + net
        h = drift / max(1.0 + net, 1e-12)
    return np.array(out)


def recompute_arm(p, plan, reg, arm, c, start, end) -> Tuple[Dict[str, Any], int]:
    cfg = plan["config"]
    syms = reg["arms"][arm]["symbols"]
    cols = np.array([p["symbols"].index(s) for s in syms])
    tg = CV.targets(p, cols, start, end, cfg)
    sim = _path(p, cols, tg, start, end, cfg["risk"], c, 1.0)
    stress = _path(p, cols, tg, start, end, cfg["risk"], c, plan["costs"]["stress_multiplier"])
    base = _baseline(p, cols, tg, start, end, cfg["risk"], c)
    net = sim["net"]
    series = {"open_ms": [p["base_ms"] + g * DAY_MS for g in range(start, end)], "net": net.tolist(),
              "gross": sim["gross"].tolist(), "cost": sim["cost"].tolist(), "net_stress": stress["net"].tolist(),
              "baseline": base.tolist(), "exposure": sim["exposure"].tolist(),
              "positions": sim["positions"].tolist(), "max_cluster": sim["max_cluster"].tolist(),
              "agg_beta": sim["agg_beta"].tolist(), "turnover": sim["turnover"].tolist()}
    metrics = {"n_bars": int(net.size), "total_net_return": float(np.prod(1.0 + net) - 1.0),
               "mean_net": CV.fsum(net) / net.size, "sd_net": float(np.std(net, ddof=1)),
               "max_drawdown": CV.max_drawdown(net), "total_cost": CV.fsum(sim["cost"]),
               "forced_delisting_exits": sim["forced"], "participation_clips": sim["clips"],
               "baseline_total_return": float(np.prod(1.0 + base) - 1.0),
               "stress_total_net_return": float(np.prod(1.0 + stress["net"]) - 1.0)}
    return {"series": series, "metrics": metrics}, sim["free"]


def recompute_paired(plan, arms) -> Dict[str, Any]:
    te = plan["config"]["test"]
    b = te["bootstrap"]
    boot = lambda v: CV.circular_bootstrap(np.asarray(v, dtype=float), b["block_bars"], b["n_boot"], b["seed"])  # noqa
    sn, sb = arms["narrow"]["series"], arms["broad"]["series"]
    diff = np.array(sb["net"]) - np.array(sn["net"])
    up, down = boot(diff), boot(-diff)
    p_two = min(1.0, 2.0 * min(up["p_one_sided_le_0"], down["p_one_sided_le_0"]))
    pvals, vs = {"broad_vs_narrow": p_two}, {}
    for arm in ARMS:
        s = arms[arm]["series"]
        vs[arm] = boot(np.array(s["net"]) - np.array(s["baseline"]))
        pvals[f"{arm}_vs_baseline"] = vs[arm]["p_one_sided_le_0"]
    adj = CV.holm(pvals)
    detected = adj["broad_vs_narrow"] <= te["holm_alpha"] and (up["ci_low"] > 0 or up["ci_high"] < 0)
    label = ("FIXTURE_NO_DIFFERENCE" if not detected else
             "FIXTURE_DIFFERENCE_BROAD_AHEAD" if up["mean"] > 0 else "FIXTURE_DIFFERENCE_NARROW_AHEAD")
    return {"label": label, "paired": {"n_bars": int(diff.size), **up, "p_two_sided": p_two,
                                       "holm_adjusted_p": adj["broad_vs_narrow"],
                                       "sd_per_bar": float(np.std(diff, ddof=1)),
                                       "stress_2x_costs": boot(np.array(sb["net_stress"]) - np.array(sn["net_stress"]))},
            "vs_baseline": vs, "holm_adjusted": dict(sorted(adj.items()))}


def _verify(st, plan_sha, intake_state, calibration_state, anchor) -> Dict[str, List[str]]:
    led = st.ledger()                                         # Refusal on any integrity problem
    checks: Dict[str, List[str]] = {}
    reg, ev_files = led["plans"].get(plan_sha), led["evaluations"].get(plan_sha)
    if reg is None or ev_files is None:
        return {"registered_and_evaluated": ["the plan is not both registered and evaluated in this state"]}
    plan = reg["plan"]
    ev, outs = ev_files["evaluation.json"], {a: ev_files[f"{a}.json"] for a in ARMS}
    raw = PC.MI._read_regular(os.path.join(st.plan_dir(plan_sha), PC.PLAN_NAME), PC.MI.MAX_CALIBRATION_BYTES)
    checks["plan_hash"] = ([] if sha256_bytes(raw) == plan_sha and json.loads(raw.decode("utf-8")) == plan
                           else ["the stored plan does not hash to the plan id or differs from the registration"])
    if anchor is not None and anchor != plan_sha:
        checks["plan_hash"].append("the plan hash differs from the external anchor")
    lab = []
    for name, rec in (("registration", reg), ("evaluation", ev)):
        lab += [f"{name}: {k} is not false" for k in PC.FLAGS_FALSE if rec.get(k) is not False]
    if reg["mode"] != PC.FIXTURE or ev.get("mode") != PC.FIXTURE or PC.REAL_CONFIRMATORY_ACCESS:
        lab.append("only FIXTURE plans may be evaluated while real confirmatory access is disabled")
    if reg.get("label") != PC.LABEL or ev.get("evidence") != PC.LABEL:
        lab.append("the fixture label is missing or changed")
    checks["labels"] = lab
    j = st.journal()
    t_reg = next(parse_iso(e["time"]) for e in j if e["event"] == "REGISTERED" and e["plan_sha256"] == plan_sha)
    t_ev = next(parse_iso(e["time"]) for e in j if e["event"] == "EVALUATED" and e["plan_sha256"] == plan_sha)
    pc = [f"{x['code']}: {x['detail']}" for x in PC.check_plan(plan, t_reg)]
    if not t_reg <= t_ev:
        pc.append("evaluated before it was registered")
    if t_ev >= parse_iso(plan["expires_at"]):
        pc.append("evaluated after the plan expired")
    checks["plan_contract"] = pc
    ip, costs = PC.check_inputs(plan, intake_state, calibration_state)
    checks["inputs_unchanged"] = [f"{x['code']}: {x['detail']}" for x in ip] + (
        [] if ip or costs == reg["costs"] else ["the per-pair costs differ from the registration"])
    try:
        mh = CV.min_holdout(plan["power"])["min_holdout_bars"]
        checks["power"] = ([] if mh == reg["power"]["min_holdout_bars"] and plan["protocol"]["holdout_bars"] >= mh
                           else [f"recomputed minimum holdout {mh} vs registered {reg['power']['min_holdout_bars']}"])
    except CV.ValidationFailure as e:
        checks["power"] = [str(e)]
    if ip:
        return checks
    last = date.fromisoformat(plan["protocol"]["holdout_first"]) + timedelta(days=plan["protocol"]["holdout_bars"] - 1)
    p = _panel(plan, PC.load_rows(plan, intake_state, last), last)
    start, end = PC.MI.WARMUP_BARS, PC.MI.WARMUP_BARS + plan["protocol"]["holdout_bars"]
    cfg = plan["config"]
    scr = CV.screen(p["close"][:start], p["qvol"][:start], p["symbols"], p["clusters"], cfg["screen"])
    sc = []
    if scr["ranking"] != reg["screen"]["ranking"] or set(scr["excluded"]) != set(reg["screen"]["excluded"]):
        sc.append("the warm-up screen does not reproduce the registered ranking and exclusions")
    ranked = [r["symbol"] for r in scr["ranking"]]
    n, b = plan["universe"]["narrow"], plan["universe"]["broad"]
    if reg["arms"]["narrow"]["symbols"] != ranked[:n] or reg["arms"]["broad"]["symbols"] != ranked[:b]:
        sc.append("the arms are not the top-n and top-b of the warm-up ranking")
    checks["screen"] = sc
    w = ev["window"]
    checks["window"] = [] if (w["start_index"], w["end_index"], w["first_open_ms"], w["last_open_ms"]) == (
        start, end, p["base_ms"] + start * DAY_MS, p["base_ms"] + (end - 1) * DAY_MS) else ["window differs"]
    c = {"fee": float(costs["fee_per_side"]), "y": float(costs["impact_y"]),
         "hs": np.array([costs["half_spread"][s] for s in p["symbols"]]),
         "sig": np.array([costs["sigma_daily"][s] for s in p["symbols"]]), "delist": float(costs["delist_exit_multiplier"])}
    mine, cost_problems = {}, []
    for arm in ARMS:
        mine[arm], free = recompute_arm(p, plan, reg, arm, c, start, end)
        o = outs[arm]
        checks[f"arm_{arm}"] = CV.mismatches({"series": o["series"], "metrics": o["metrics"]}, mine[arm], arm) + (
            [] if o["symbols"] == reg["arms"][arm]["symbols"] and ev["arms"][arm]["metrics"] == o["metrics"] and
            ev["arms"][arm]["series_sha256"] == o["series_sha256"] ==
            sha256_bytes(json.dumps(o["series"], sort_keys=True).encode()) else [f"{arm}: outcome and evaluation disagree"])
        s = o["series"]
        if free:
            cost_problems.append(f"{arm}: {free} traded bars cost nothing")
        if CV.mismatches(s["net"], (np.array(s["gross"]) - np.array(s["cost"])).tolist()):
            cost_problems.append(f"{arm}: net is not gross minus cost")
    checks["costs"] = cost_problems
    rec = {k: ev[k] for k in ("label", "paired", "vs_baseline", "holm_adjusted")}
    checks["paired"] = CV.mismatches(rec, recompute_paired(plan, mine), "evaluation")
    return checks


def verify(plan_sha: str, intake_state: str, calibration_state: str, state_dir: Optional[str] = None,
           expect_plan_sha256: Optional[str] = None, now=None) -> Dict[str, Any]:
    now = now or utcnow()
    st = PC.PaperState(state_dir)
    base = {"command": "verify", "plan_sha256": plan_sha, "now": iso(now), "writes": "none (read-only)"}
    try:
        checks = _verify(st, plan_sha, intake_state, calibration_state, expect_plan_sha256)
    except PC.Refusal as r:
        return {**base, "status": "REFUSED", "exit_code": EXIT_REFUSED, "problems": [PC._p(r.code, r.detail)]}
    except (CV.ValidationFailure, KeyError, TypeError, ValueError) as e:
        checks = {"recompute": [f"{e.__class__.__name__}: {e}"]}
    failed = sorted(k for k, v in checks.items() if v)
    return {**base, "status": "REJECTED_MISMATCH" if failed else "VERIFIED", "exit_code": EXIT_REJECTED if failed
            else EXIT_OK, "failed_checks": failed, "checks": {k: v[:20] for k, v in sorted(checks.items())},
            "problems": []}


def main(argv: Optional[List[str]] = None) -> int:
    ap = PC.MI._Parser(prog="python -m core.paper_verify", description=__doc__.split("\n")[0])
    ap.add_argument("--state-dir", default=None, help="paper-test state folder (default state/paper_wire)")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("verify", help="recompute one evaluated plan (read-only)")
    p.add_argument("--plan", required=True)
    p.add_argument("--intake-state", required=True)
    p.add_argument("--calibration-state", required=True)
    p.add_argument("--expect-plan-sha256", default=None)
    a = ap.parse_args(argv)
    if a.cmd != "verify":
        ap.error("the only command is verify")
    try:
        out = verify(a.plan, a.intake_state, a.calibration_state, a.state_dir, a.expect_plan_sha256)
    except PC.Refusal as r:
        out = {"command": "verify", "status": "REFUSED", "exit_code": EXIT_REFUSED, "problems": [PC._p(r.code,
                                                                                                    r.detail)]}
    print(json.dumps(out, indent=1, sort_keys=True))
    return out["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
