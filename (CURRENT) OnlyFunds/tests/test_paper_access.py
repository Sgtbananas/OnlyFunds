"""P4 ACCESS-PREP: the two-phase plan, the gates G1-G7, VOID_DATA and the once-only HOLDOUT, on synthetic fixtures.

Everything is generated at test time for fixture symbols (``ZZ…USDT``, seeded random walks) and imported through the
intake into temporary folders, on the real calendar (EXPLORATION 2024, warm-up 2027-01-01..2027-04-30, holdout from
2027-05-01) with a **simulated UTC clock** passed to the Python API. The per-pair costs come from a FIXTURE
calibration; the intake's pinned calibration is a test-made record (the intake refuses to pin fixture calibrations).
Nothing is fetched, no real data exists and production real access stays disabled.
"""
import ast
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from core import cost_calibration as CC
from core import market_intake as MI
from core import paper_access as A
from core import paper_contract as PC
from core import paper_wire as PW
from core import universe_comparison as U
from core.research_engine import datasets as RD
from tests.shared_fixture import shared
from tests.test_market_intake import make_bundle, make_calibration, tree

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTC = timezone.utc
NORMAL = tuple(f"ZZ{c}USDT" for c in "ABCDEFGHIJK")
GONE = "ZZGONEUSDT"                         # its warm-up ends 2027-04-25: missing from 2027-04-26
SYMS = NORMAL + (GONE,)
H = 40                                      # holdout bars (the fixture power minimum is 32)
EXP = [date(2024, 7, 1) + timedelta(days=i) for i in range(184)]           # .. 2024-12-31
WARM = [date(2027, 1, 1) + timedelta(days=i) for i in range(120)]          # .. 2027-04-30
HOLD_LAST = date(2027, 5, 1) + timedelta(days=H - 1)                       # 2027-06-09
HOLD = [date(2027, 5, 1) + timedelta(days=i) for i in range(H + 10)]       # 10 bars past the window
T_CAL = datetime(2026, 11, 9, 12, tzinfo=UTC)
T_PIN = datetime(2026, 12, 15, tzinfo=UTC)
T_LOCK = datetime(2026, 12, 20, tzinfo=UTC)
T_WARM = datetime(2027, 5, 1, 2, tzinfo=UTC)
T_REG = datetime(2027, 5, 4, 1, tzinfo=UTC)          # 2027-04-26 (GONE's missing day) is due from 2027-05-04
T_APPROVE = datetime(2027, 5, 5, tzinfo=UTC)
T_HOLD = datetime(2027, 6, 20, 1, tzinfo=UTC)
T_EVAL = datetime(2027, 6, 20, 12, tzinfo=UTC)
DUE = datetime(2027, 6, 17, tzinfo=UTC)              # HOLD_LAST + 1 day + the 7-day wait
FEE = "FIXTURE: synthetic regular-tier fee schedule for the paper-access tests; not evidence\n"
ALL_DAYS = EXP + WARM + HOLD + [HOLD[-1] + timedelta(days=1)]   # one more for the late-import test


def _walks():
    out, mkt = {}, np.random.Generator(np.random.PCG64(4)).normal(0, 0.01, len(ALL_DAYS) + 1)
    for i, s in enumerate(SYMS):
        g = np.random.Generator(np.random.PCG64(4000 + i))
        r = 0.5 * mkt + g.normal(0, 0.015 + 0.001 * i, len(ALL_DAYS) + 1)
        close = 30.0 * (1 + i) * np.exp(np.cumsum(r))
        vol = 10 ** (4 + 0.2 * i) * np.exp(g.normal(0, 0.3, len(ALL_DAYS) + 1))
        u = g.random((len(ALL_DAYS) + 1, 2))
        for k, d in enumerate(ALL_DAYS):
            o, c = close[k], close[k + 1]
            out[(s, d)] = (o, max(o, c) * (1 + 0.01 * u[k, 0]), min(o, c) * (1 - 0.01 * u[k, 1]), c, vol[k])
    return out


WALK = _walks()


def walk_line(sym, d):
    o, h, lo, c, v = WALK[(sym, d)]
    t = int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp()) * 1000
    f = {"open_time": t, "open": f"{o:.6f}", "high": f"{h:.6f}", "low": f"{lo:.6f}", "close": f"{c:.6f}",
         "volume": f"{v:.4f}", "close_time": t + MI.DAY_MS - 1, "quote_volume": f"{v * c:.4f}", "count": 100,
         "taker_buy_volume": f"{v / 2:.4f}", "taker_buy_quote_volume": f"{v * c / 2:.4f}", "ignore": "0"}
    return ",".join(str(f[k]) for k in MI.ARCHIVE_HEADER.split(","))


def imp(root, intake, role, days_by_sym, retrieved, now):
    out = MI.import_bundle(make_bundle(root, role, days_by_sym, retrieved_at=retrieved.isoformat(), line=walk_line),
                           intake, now=now)
    assert out["status"] == "ACCEPTED", out
    return out


def calibrate(root, intake, cal_state, fps):
    os.makedirs(root)
    open(os.path.join(root, "fee_schedule.txt"), "w", newline="\n").write(FEE)
    plan = {"schema": CC.PLAN_SCHEMA, "method": {"id": CC.METHOD["id"], "version": CC.METHOD["version"]},
            "mode": "FIXTURE", "venue": "binance_spot", "quote": "USDT", "fee_basis": "regular_tier",
            "prepared_by": "fixture operator", "sample": {"role": "EXPLORATION", "window_end": "2024-12-31",
                                                          "symbols": dict(fps)},
            "parameters": {"lookback_bars": 90, "impact_y": 1.0, "spread_floor_tiers": [
                {"min_adv_quote": 1e7, "floor_half_spread": 0.0002}, {"min_adv_quote": 0, "floor_half_spread": 0.001}]},
            "fee_evidence": {"path": "fee_schedule.txt", "sha256": hashlib.sha256(FEE.encode()).hexdigest(),
                             "kind": "regular_tier_fee_schedule_capture", "tier": "regular", "as_of": "2026-11-01",
                             "taker_per_side": 0.001, "maker_per_side": 0.001, "fixture": True},
            "budgets": {"max_symbols": 20, "max_total_bars": 100000, "max_seconds": 60}}
    json.dump(plan, open(os.path.join(root, CC.PLAN_NAME), "w"), indent=1)
    pr = CC.preregister(root, intake, cal_state, now=T_CAL)
    assert pr["status"] == "PREREGISTERED", pr
    out = CC.run(pr["plan_sha256"], intake, cal_state, now=T_CAL)
    assert out["status"] == "COMPUTED", out
    return pr["plan_sha256"], out["calibration_sha256"]


def plan_dict(w, seed=7, **top):
    plan = {"schema": A.PLAN_SCHEMA, "mode": "FIXTURE", "prepared_by": "fixture operator",
            "expires_at": "2027-12-31T00:00:00+00:00",
            "protocol": {"warmup_first": "2027-01-01", "warmup_bars": 120, "holdout_first": "2027-05-01",
                         "holdout_bars": H},
            "candidates": {"symbols": dict(w["fps"]), "clusters": {s: i % 3 for i, s in enumerate(SYMS)},
                           "narrow": 5, "broad": 8},
            "calibration": {"plan_sha256": w["cal_plan"], "calibration_sha256": w["cal_sha"]},
            "config": {"signal": dict(PC.SIGNAL),
                       "screen": {"volume_lookback_bars": 90, "min_listing_age_bars": 120,
                                  "min_median_quote_volume": 1000.0, "excluded_symbols": []},
                       "risk": {"gross_cap": 1.0, "max_weight_per_pair": 0.2, "cluster_cap": 0.5, "beta_cap": 0.9,
                                "beta_lookback_bars": 90, "beta_min_obs": 30, "max_participation": 0.05,
                                "starting_capital": 25000.0},
                       "test": {"bootstrap": {"block_bars": 10, "n_boot": 400, "seed": seed}, "holm_alpha": 0.05,
                                "family": list(PC.FAMILY)}},
            "costs": {"delist_exit_multiplier": 3.0, "stress_multiplier": 2.0},
            "power": {"effect_per_bar": 0.006, "sd_per_bar": 0.01, "alpha": 0.05, "family_size": 3, "power": 0.8,
                      "two_sided": True, "variance_inflation": 1.0},
            "budgets": {"max_symbols": 20, "max_cells": 100000, "max_seconds": 300},
            "gates": copy.deepcopy(A.GATE_DEFAULTS)}
    plan.update(top)
    return plan


def write_plan(root, plan):
    os.makedirs(root, exist_ok=True)
    json.dump(plan, open(os.path.join(root, A.PLAN_NAME), "w"), indent=1)
    return root


def write_approval(root, rec):
    os.makedirs(root, exist_ok=True)
    json.dump(rec, open(os.path.join(root, A.APPROVAL_NAME), "w"), indent=1)
    return root


def approval(psha, reg_sha, anchor, **over):
    rec = {"schema": A.APPROVAL_SCHEMA, "plan_sha256": psha, "registration_sha256": reg_sha, "anchor_sha256": anchor,
           "approved_by": "fixture operator", "approved_at": "2027-05-04T12:00:00+00:00",
           "statement": A.APPROVAL_STATEMENT}
    rec.update(over)
    return rec


def codes(out):
    return sorted({p["code"] for p in out["problems"]})


def refused(fn, *a, **k):
    with pytest.raises(MI.Refusal) as e:
        fn(*a, **k)
    return e.value.code


def copy_state(src, dst):
    """A private copy of a state folder (about 8,400 small files). Contents only, no timestamps: nothing reads them."""
    jobs = []
    shutil.copytree(src, dst, copy_function=lambda a, b: jobs.append((a, b)))      # folders now, files below
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda job: shutil.copyfile(*job), jobs))                    # list(): a failed copy raises
    return dst


# ======================================================================== the shared synthetic world
def build_world(root):
    w = {"root": root}
    i0, cal = str(root / "intake0"), str(root / "cal")
    imp(str(root / "b_exp"), i0, "EXPLORATION", {s: EXP for s in SYMS}, datetime(2025, 1, 2, tzinfo=UTC), T_CAL)
    st = MI.status(i0, now=T_CAL)
    w["fps"] = {s: st["roles"]["EXPLORATION"]["series"][s]["fingerprint"] for s in SYMS}
    w["cal_plan"], w["cal_sha"] = calibrate(str(root / "calplan"), i0, cal, w["fps"])
    pin = MI.pin_calibration(make_calibration(str(root / "intake_cal")), i0, now=T_PIN)
    assert pin["status"] == "PINNED", pin
    w.update(intake0=i0, cal=cal)
    for name, seed in (("A", 7), ("B", 8)):
        acc = str(root / f"access{name}0")
        out = A.lock(write_plan(str(root / f"plan{name}"), plan_dict(w, seed)), i0, cal, acc, now=T_LOCK)
        assert out["status"] == "LOCKED", out
        w[f"access{name}0"], w[name], w[f"anchor{name}"] = acc, out["plan_sha256"], out["anchor_sha256"]
    # warm-up imported once complete; GONE's series ends 2027-04-25
    i1 = copy_state(i0, str(root / "intake1"))
    imp(str(root / "b_warm"), i1, "WARMUP", {s: (WARM if s != GONE else [d for d in WARM if d <= date(2027, 4, 25)])
                                            for s in SYMS}, datetime(2027, 5, 1, 1, tzinfo=UTC), T_WARM)
    w["intake1"] = i1
    a1 = copy_state(w["accessA0"], str(root / "accessA1"))
    r = A.register(w["A"], w["anchorA"], i1, cal, a1, now=T_REG)
    assert r["status"] == "REGISTERED", r
    w["regA"], w["arms"] = r["registration_sha256"], r["arms"]
    ap = A.approve(write_approval(str(root / "apprA"), approval(w["A"], w["regA"], w["anchorA"])), a1, now=T_APPROVE)
    assert ap["status"] == "APPROVED", ap
    w["accessA1"] = a1
    i2 = copy_state(i1, str(root / "intake2"))
    imp(str(root / "b_hold"), i2, "HOLDOUT", {s: HOLD for s in NORMAL}, datetime(2027, 6, 20, tzinfo=UTC), T_HOLD)
    w["intake2"] = i2
    w["trees"] = {k: tree(w[k]) for k in ("intake0", "intake1", "intake2", "cal", "accessA0", "accessB0",
                                          "accessA1")}
    return w


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    w = shared("access_world", build_world, tmp_path_factory)
    yield w
    assert {k: tree(w[k]) for k in w["trees"]} == w["trees"], "the shared states are only ever copied, never changed"


@pytest.fixture
def env(world, tmp_path):
    e = dict(world, tmp=tmp_path)
    e["intake"] = copy_state(world["intake2"], str(tmp_path / "intake"))
    e["access"] = copy_state(world["accessA1"], str(tmp_path / "access"))
    return e


def evaluate(e, now=T_EVAL, anchor=None, intake=None, access=None, psha=None):
    return A.evaluate(psha or e["A"], anchor or e["anchorA"], intake or e["intake"], e["cal"], access or e["access"],
                      now=now)


# ======================================================================== the happy path
def test_the_fixture_flow_locks_registers_approves_and_evaluates_once(env):
    out = evaluate(env)
    assert out["status"] == "EVALUATED", out
    assert out["label"].startswith("FIXTURE_") and out["label"][8:] in ("NO_DIFFERENCE", "BROAD_BETTER",
                                                                        "NARROW_BETTER")
    led = A.AccessState(env["access"]).ledger()
    ev = led["evaluations"][env["A"]]["files"]["evaluation.json"]
    assert ev["status"] == "EVALUATED" and ev["mode"] == "FIXTURE" and ev["evidence"] == A.LABEL
    assert all(ev[k] is False for k in PC.FLAGS_FALSE)
    assert ev["gates"] == {g: "passed" for g in A.GATES}
    assert ev["holdout"]["opened"] and ev["holdout"]["window"] == ["2027-05-01", HOLD_LAST.isoformat()]
    assert set(ev["holdout"]["fingerprints"]) == set(env["arms"]["broad"]["symbols"])
    assert ev["arms"]["narrow"]["symbols"] == env["arms"]["narrow"]["symbols"]
    assert set(ev["secondary"]) == {"narrow", "broad"} and ev["dsr_population"]["n_trials"] == 2
    st = MI.status(env["intake"], now=T_EVAL)
    assert st["holdout_access"]["plan_sha256"] == env["A"]
    assert st["holdout_access"]["access_sha256"] == ev["holdout"]["access_sha256"] == out["holdout_access_sha256"]
    acc = json.loads(open(MI.IntakeState(env["intake"]).access_path(ev["holdout"]["access_sha256"]), "rb").read())
    assert acc["opened_by"] == "core.paper_access.evaluate" and acc["approval_sha256"] == ev["approval_sha256"]
    s = A.status(env["access"], now=T_EVAL)
    assert s["plans"][env["A"]] == {"mode": "FIXTURE", "locked_at": "2026-12-20T00:00:00.000000+00:00",
                                    "anchor_sha256": env["anchorA"], "registered": True, "approved": True,
                                    "evaluation": "EVALUATED"}
    assert s["real_access_enabled"] is False and s["real_holdout_serving"] is False


def test_the_lock_pins_rules_fingerprints_sources_and_writes_a_checkable_anchor(world):
    led = A.AccessState(world["accessA0"]).ledger()
    lk = led["locks"][world["A"]]
    assert lk["lock"]["exploration_fingerprints"] == world["fps"]
    assert lk["lock"]["source_sha256"] == PC.source_hashes(A.SOURCES)
    assert set(A.SOURCES) >= {"core/paper_access.py", "core/market_intake.py", "core/paper_wire.py",
                              "core/stats/dsr.py"}
    assert lk["lock"]["intake"]["policy_sha256"] == MI.policy_sha256()
    assert lk["lock"]["protocol"]["evaluation_due"] == "2027-06-17T00:00:00.000000+00:00"
    path = os.path.join(world["accessA0"], "locks", world["A"], A.ANCHOR_NAME)
    text = open(path, "rb").read()
    assert hashlib.sha256(text).hexdigest() == world["anchorA"]
    assert f"plan_sha256: {world['A']}".encode() in text and b"source core/paper_access.py: " in text
    plan = json.load(open(os.path.join(world["accessA0"], "locks", world["A"], A.PLAN_NAME)))
    assert plan["gates"] == A.GATE_DEFAULTS and plan["config"]["test"]["bootstrap"]["seed"] == 7


def test_registration_pins_the_warm_up_and_screens_on_warm_up_bars_only(world):
    reg = A.AccessState(world["accessA1"]).ledger()["registrations"][world["A"]]["record"]
    st = MI.status(world["intake1"], now=T_REG)
    assert reg["warmup"]["fingerprints"] == {s: st["roles"]["WARMUP"]["series"][s]["fingerprint"] for s in SYMS}
    assert reg["warmup"]["missing_days"] == {**{s: None for s in NORMAL}, GONE: "2027-04-26"}
    assert GONE in reg["screen"]["excluded"] and len(reg["screen"]["ranking"]) == 11
    rows = {s: RD.csv_to_rows(MI.IntakeState(world["intake1"]).read_series("WARMUP", s)["csv"]) for s in SYMS}
    plan = A.AccessState(world["accessA1"]).ledger()["locks"][world["A"]]["plan"]
    panel = PW.build_panel(A.view(plan, SYMS), rows, MI.WARMUP_LAST)
    assert U.screen(panel.upto(120), plan["config"]) == reg["screen"]
    assert reg["arms"] == U.choose_arms(reg["screen"], 5, 8)
    assert set(reg["arms"]["narrow"]["symbols"]) < set(reg["arms"]["broad"]["symbols"])


def test_registration_never_reads_the_holdout(world, tmp_path, monkeypatch):
    acc = copy_state(world["accessA0"], str(tmp_path / "acc"))
    roles = []
    orig = MI.SeriesReader.read_series
    monkeypatch.setattr(MI.SeriesReader, "read_series", lambda self, role, sym: roles.append(role) or
                        orig(self, role, sym))
    out = A.register(world["A"], world["anchorA"], world["intake2"], world["cal"], acc, now=T_REG)
    assert out["status"] == "REGISTERED" and set(roles) == {"WARMUP"}


def test_the_evaluation_equals_a_direct_per_pair_cost_simulation_of_the_served_bars(env):
    out = evaluate(env)
    assert out["status"] == "EVALUATED"
    led = A.AccessState(env["access"]).ledger()
    plan, reg = led["locks"][env["A"]]["plan"], led["registrations"][env["A"]]["record"]
    lock = led["locks"][env["A"]]["lock"]
    reader = MI.IntakeState(env["intake"]).reader(holdout_access=out["holdout_access_sha256"])
    members = reg["arms"]["broad"]["symbols"]
    rows = {s: RD.csv_to_rows(reader.read_series("WARMUP", s)["csv"]) +
            RD.csv_to_rows(reader.read_series("HOLDOUT", s)["csv"]) for s in members}
    assert all(r[-1]["created_at"] == PC.day_ms(HOLD_LAST) for r in rows.values()), "nothing after the window"
    panel = PW.build_panel(A.view(plan, members), rows, HOLD_LAST)
    ca = PW.cost_arrays(panel, lock["costs"])
    for arm in ("narrow", "broad"):
        sim = PW.simulate(panel, reg["arms"][arm]["symbols"], 120, 120 + H, plan["config"], ca)
        got = led["evaluations"][env["A"]]["files"][f"{arm}.json"]["series"]
        assert got["net"] == sim["net"].tolist() and got["cost"] == sim["cost"].tolist()
        assert sum(got["cost"]) > 0
        hs = lock["costs"]["half_spread"]
        assert len({hs[s] for s in reg["arms"][arm]["symbols"]}) > 1, "costs are per pair"


def test_secondary_gate_uses_the_cumulative_population_dsr_and_reports_independent_positions(env):
    assert evaluate(env)["status"] == "EVALUATED"
    led = A.AccessState(env["access"]).ledger()
    ev = led["evaluations"][env["A"]]["files"]
    SD = U.SD
    sharpe = {f"{env['A']}:{a}": SD.sharpe_moments(ev[f"{a}.json"]["series"]["net"]).sharpe for a in U.ARMS}
    pop = SD.TrialPopulation("x", sharpe, 2, 365.0, "test")
    for arm in U.ARMS:
        sec = ev["evaluation.json"]["secondary"][arm]
        want = SD.deflated_sharpe(pop, f"{env['A']}:{arm}", SD.sharpe_moments(ev[f"{arm}.json"]["series"]["net"]))
        assert sec["dsr"]["dsr"] == pytest.approx(want.dsr) and sec["dsr"]["n_trials"] == 2
        assert sec["met"] is (not [r for r in sec["reasons"] if r != "all secondary checks met"])
        if sec["dsr"]["dsr"] < 0.95:
            assert any(r.startswith("DSR ") for r in sec["reasons"]) and sec["met"] is False
        d = ev["evaluation.json"]["diagnostics"]["independent_positions"][arm]
        assert d["bars"] == H and d["mean"] is not None and 0 <= d["min"] <= d["max"] <= len(
            ev[f"{arm}.json"]["symbols"])
    assert ev["evaluation.json"]["dsr_population"]["trial_ids"] == sorted(sharpe)


def test_a_dsr_that_cannot_be_computed_fails_the_secondary_gate_closed(env, monkeypatch):
    monkeypatch.setattr(U.SD, "TrialPopulation", lambda **k: (_ for _ in ()).throw(U.SD.DegenerateInput("flat")))
    assert evaluate(env)["status"] == "EVALUATED"
    ev = A.AccessState(env["access"]).ledger()["evaluations"][env["A"]]["files"]["evaluation.json"]
    for arm in U.ARMS:
        assert ev["secondary"][arm]["met"] is False and ev["secondary"][arm]["dsr"] is None
        assert any("DSR unavailable" in r for r in ev["secondary"][arm]["reasons"])


# ======================================================================== dates and the simulated clock
def test_lock_date_boundary(world, tmp_path):
    p = write_plan(str(tmp_path / "p"), plan_dict(world))
    ok = A.lock(p, world["intake0"], world["cal"], str(tmp_path / "a"), now=datetime(2026, 12, 31, 23, 59, 59,
                                                                                    tzinfo=UTC))
    assert ok["status"] == "LOCKED"
    late = A.lock(p, world["intake0"], world["cal"], str(tmp_path / "b"), now=datetime(2027, 1, 1, tzinfo=UTC))
    assert late["status"] == "REJECTED" and "LOCK_TOO_LATE" in codes(late)
    fresh = A.lock(p, world["intake1"], world["cal"], str(tmp_path / "c"), now=T_LOCK)
    assert fresh["status"] == "REJECTED" and codes(fresh) == ["LOCK_TOO_LATE"]


def test_registration_date_and_warm_up_wait_boundaries(world, tmp_path):
    acc = copy_state(world["accessA0"], str(tmp_path / "acc"))
    early = A.register(world["A"], world["anchorA"], world["intake1"], world["cal"], acc,
                       now=datetime(2027, 4, 30, 23, 59, 59, tzinfo=UTC))
    assert codes(early) == ["NOT_YET_ELIGIBLE"]
    wait = A.register(world["A"], world["anchorA"], world["intake1"], world["cal"], acc,
                      now=datetime(2027, 5, 3, 23, 59, 59, tzinfo=UTC))
    assert codes(wait) == ["NOT_YET_DUE"] and GONE in wait["problems"][0]["detail"]
    ok = A.register(world["A"], world["anchorA"], world["intake1"], world["cal"], acc,
                    now=datetime(2027, 5, 4, tzinfo=UTC))
    assert ok["status"] == "REGISTERED" and ok["registration_sha256"] != world["regA"]   # another time, same arms
    assert ok["arms"] == world["arms"]


def test_the_evaluation_waits_for_the_last_holdout_day_plus_seven_days(env):
    out = evaluate(env, now=DUE - timedelta(seconds=1))
    assert codes(out) == ["NOT_YET_DUE"]
    assert "holdout_access" not in MI.status(env["intake"], now=T_EVAL), "the holdout was not opened"
    assert evaluate(env, now=DUE)["status"] == "EVALUATED"


def test_expired_plans_are_refused(env):
    out = evaluate(env, now=datetime(2027, 12, 31, tzinfo=UTC))
    assert "PLAN_EXPIRED" in codes(out)


# ======================================================================== denied gates
def test_a_wrong_typed_anchor_is_refused_at_registration_and_evaluation(world, env, tmp_path):
    acc = copy_state(world["accessA0"], str(tmp_path / "acc"))
    bad = "0" * 64
    assert codes(A.register(world["A"], bad, world["intake1"], world["cal"], acc, now=T_REG)) == ["ANCHOR_MISMATCH"]
    assert codes(evaluate(env, anchor=bad)) == ["ANCHOR_MISMATCH"]
    assert codes(evaluate(env, anchor=env["anchorB"])) == ["ANCHOR_MISMATCH"]
    assert "holdout_access" not in MI.status(env["intake"], now=T_EVAL)


def test_a_tampered_anchor_or_lock_file_refuses_every_command(env):
    path = os.path.join(env["access"], "locks", env["A"], A.ANCHOR_NAME)
    data = open(path, "rb").read()
    open(path, "wb").write(data.replace(b"mode: FIXTURE", b"mode: FIXTURX"))
    assert refused(evaluate, env) == "STATE_INTEGRITY"
    assert A.status(env["access"], now=T_EVAL)["status"] == "INTEGRITY_FAILURE"
    open(path, "wb").write(data)
    lpath = os.path.join(env["access"], "locks", env["A"], "lock.json")
    open(lpath, "ab").write(b" ")
    assert refused(evaluate, env) == "STATE_INTEGRITY"


def test_a_consistent_forgery_of_lock_and_anchor_is_caught_by_the_journal_and_the_typed_anchor(env):
    d = os.path.join(env["access"], "locks", env["A"])
    lock = json.load(open(os.path.join(d, "lock.json")))
    lock["costs"]["fee_per_side"] = 0.0
    lb = MI._json_bytes(lock)
    open(os.path.join(d, "lock.json"), "wb").write(lb)
    open(os.path.join(d, A.ANCHOR_NAME), "wb").write(A.anchor_text(lock, hashlib.sha256(lb).hexdigest()))
    assert refused(evaluate, env) == "STATE_INTEGRITY"


def test_changed_method_sources_are_refused(world, env, tmp_path, monkeypatch):
    real = PC.source_hashes
    monkeypatch.setattr(PC, "source_hashes", lambda files: {**real(files), "core/paper_access.py": "0" * 64})
    acc = copy_state(world["accessA0"], str(tmp_path / "acc"))
    assert refused(A.register, world["A"], world["anchorA"], world["intake1"], world["cal"], acc, now=T_REG) == \
        "METHOD_SOURCE_CHANGED"
    assert refused(evaluate, env) == "METHOD_SOURCE_CHANGED"
    assert "holdout_access" not in MI.status(env["intake"], now=T_EVAL)


def test_the_typed_approval_is_required_and_checked(world, tmp_path):
    acc = copy_state(world["accessA0"], str(tmp_path / "acc"))
    reg = A.register(world["A"], world["anchorA"], world["intake1"], world["cal"], acc, now=T_REG)
    rs, i2 = reg["registration_sha256"], copy_state(world["intake2"], str(tmp_path / "i"))
    ev = A.evaluate(world["A"], world["anchorA"], i2, world["cal"], acc, now=T_EVAL)
    assert codes(ev) == ["APPROVAL_MISSING"]
    cases = [({"statement": "I approve"}, "APPROVAL_STATEMENT"),
             ({"registration_sha256": "1" * 64}, "APPROVAL_MISMATCH"),
             ({"anchor_sha256": world["anchorB"]}, "ANCHOR_MISMATCH"),
             ({"approved_at": "2027-05-03T00:00:00+00:00"}, "APPROVAL_TIME"),
             ({"approved_at": "2027-05-06T00:00:00+00:00"}, "APPROVAL_TIME"),
             ({"approved_by": " "}, "APPROVAL_SCHEMA"),
             ({"plan_sha256": world["B"]}, "NOT_REGISTERED")]
    for i, (over, code) in enumerate(cases):
        out = A.approve(write_approval(str(tmp_path / f"ap{i}"), approval(world["A"], rs, world["anchorA"], **over)),
                        acc, now=T_APPROVE)
        assert out["status"] == "REJECTED" and code in codes(out), (over, out)
    good = write_approval(str(tmp_path / "good"), approval(world["A"], rs, world["anchorA"]))
    assert A.approve(good, acc, now=T_APPROVE)["status"] == "APPROVED"
    assert A.approve(good, acc, now=T_APPROVE)["status"] == "ALREADY_APPROVED"
    other = A.approve(write_approval(str(tmp_path / "other"), approval(world["A"], rs, world["anchorA"],
                                                                        approved_by="someone else")),
                      acc, now=T_APPROVE)
    assert codes(other) == ["APPROVAL_EXISTS"]
    assert A.evaluate(world["A"], world["anchorA"], i2, world["cal"], acc, now=T_EVAL)["status"] == "EVALUATED"


def test_too_few_screened_pairs_fail_g3(world, tmp_path):
    def high_bar(p):
        p["config"]["screen"]["min_median_quote_volume"] = 3e7
        return p
    acc = str(tmp_path / "acc")
    lk = A.lock(write_plan(str(tmp_path / "p"), high_bar(plan_dict(world))), world["intake0"], world["cal"], acc,
                now=T_LOCK)
    assert lk["status"] == "LOCKED"
    out = A.register(lk["plan_sha256"], lk["anchor_sha256"], world["intake1"], world["cal"], acc, now=T_REG)
    assert codes(out) == ["INSUFFICIENT_PAIRS"] and "(G3)" in out["problems"][0]["detail"]


def test_changed_inputs_after_the_lock_or_registration_are_refused(world, env, tmp_path):
    cal = copy_state(world["cal"], str(tmp_path / "cal"))
    rec = os.path.join(CC.CalibrationState(cal).run_dir(world["cal_plan"]), "calibration", MI.CALIBRATION_NAME)
    open(rec, "ab").write(b" ")
    acc = copy_state(world["accessA0"], str(tmp_path / "acc"))
    with pytest.raises(MI.Refusal):            # the calibration state's own ledger catches the edited record
        A.register(world["A"], world["anchorA"], world["intake1"], cal, acc, now=T_REG)
    # GONE's warm-up gains its last days after registration: the pinned WARMUP fingerprint no longer matches
    imp(str(tmp_path / "late"), env["intake"], "WARMUP", {GONE: [date(2027, 4, 26) + timedelta(days=i)
                                                                for i in range(5)]},
        datetime(2027, 6, 20, 2, tzinfo=UTC), datetime(2027, 6, 20, 3, tzinfo=UTC))
    out = evaluate(env)
    assert codes(out) == ["INPUT_MISMATCH"] and GONE in out["problems"][0]["detail"]
    assert "holdout_access" not in MI.status(env["intake"], now=T_EVAL)


# ======================================================================== VOID_DATA
def _holdout_world(world, tmp_path, ending):
    """intake1 + a holdout where the pairs in ``ending`` stop after the given day."""
    i = copy_state(world["intake1"], str(tmp_path / "intake"))
    days = {s: [d for d in HOLD if d <= ending.get(s, HOLD[-1])] for s in NORMAL}
    imp(str(tmp_path / "hold"), i, "HOLDOUT", {s: v for s, v in days.items() if v}, datetime(2027, 6, 20, tzinfo=UTC),
        T_HOLD)
    return i


def test_half_the_active_pairs_missing_one_due_holdout_day_voids_the_evaluation(world, tmp_path):
    members = world["arms"]["broad"]["symbols"]
    i = _holdout_world(world, tmp_path, {s: date(2027, 5, 19) for s in members[:4]})     # 4 of 8 miss 2027-05-20
    acc = copy_state(world["accessA1"], str(tmp_path / "acc"))
    out = A.evaluate(world["A"], world["anchorA"], i, world["cal"], acc, now=T_EVAL)
    assert out["status"] == "VOID_DATA" and out["exit_code"] == 0
    assert out["void_data"] == [{"date": "2027-05-20", "missing": 4, "active": 8, "symbols": sorted(members[:4])}]
    ev = A.AccessState(acc).ledger()["evaluations"][world["A"]]
    assert ev["status"] == "VOID_DATA" and set(ev["files"]) == {"evaluation.json"}
    assert ev["files"]["evaluation.json"]["holdout"]["opened"] is False
    assert "holdout_access" not in MI.status(i, now=T_EVAL), "a void evaluation never opens the holdout"
    assert A.evaluate(world["A"], world["anchorA"], i, world["cal"], acc, now=T_EVAL)["status"] == "ALREADY_EVALUATED"


def test_fewer_than_half_missing_runs_through_forced_exits(world, tmp_path):
    members = world["arms"]["broad"]["symbols"]
    i = _holdout_world(world, tmp_path, {s: date(2027, 5, 19) for s in members[:3]})     # 3 of 8
    acc = copy_state(world["accessA1"], str(tmp_path / "acc"))
    out = A.evaluate(world["A"], world["anchorA"], i, world["cal"], acc, now=T_EVAL)
    assert out["status"] == "EVALUATED", out
    ev = A.AccessState(acc).ledger()["evaluations"][world["A"]]["files"]["evaluation.json"]
    assert ev["holdout"]["missing_days"] == {s: ("2027-05-20" if s in members[:3] else None) for s in sorted(members)}
    assert ev["arms"]["broad"]["metrics"]["forced_delisting_exits"] >= 0


def test_a_missing_holdout_day_not_yet_past_its_wait_holds_the_evaluation(world, tmp_path):
    members = world["arms"]["broad"]["symbols"]
    i = _holdout_world(world, tmp_path, {members[0]: date(2027, 6, 8)})                  # misses 2027-06-09
    acc = copy_state(world["accessA1"], str(tmp_path / "acc"))
    out = A.evaluate(world["A"], world["anchorA"], i, world["cal"], acc, now=DUE - timedelta(seconds=1))
    assert codes(out) == ["NOT_YET_DUE"]
    assert A.evaluate(world["A"], world["anchorA"], i, world["cal"], acc, now=DUE)["status"] == "EVALUATED"


def test_a_market_wide_missing_warm_up_day_voids_the_registration(world, tmp_path):
    i = copy_state(world["intake0"], str(tmp_path / "intake"))
    cut = set(SYMS[:6])                                   # 6 of 12 candidates miss 2027-03-16
    imp(str(tmp_path / "w"), i, "WARMUP", {s: [d for d in WARM if s not in cut or d <= date(2027, 3, 15)]
                                           for s in SYMS}, datetime(2027, 5, 1, 1, tzinfo=UTC), T_WARM)
    acc = copy_state(world["accessA0"], str(tmp_path / "acc"))
    out = A.register(world["A"], world["anchorA"], i, world["cal"], acc, now=T_REG)
    assert codes(out) == ["VOID_DATA"] and "2027-03-16" in out["problems"][0]["detail"]


@pytest.mark.parametrize("missing,active,void", [(4, 8, True), (3, 8, False), (1, 2, True), (0, 8, False)])
def test_the_void_rule_is_at_least_half_of_the_active_pairs_on_one_due_day(missing, active, void):
    d = date(2027, 5, 10)
    m = {f"ZZ{i}USDT": (d if i < missing else None) for i in range(active)}
    pending, v = A.void_data(m, MI.due_from(d))
    assert pending == [] and bool(v) is void
    pending, v = A.void_data(m, MI.due_from(d) - timedelta(seconds=1))
    assert v == [] and len(pending) == missing


def test_pairs_that_already_ended_are_not_active_on_later_days():
    m = {"ZZAUSDT": date(2027, 5, 2), "ZZBUSDT": date(2027, 5, 2), "ZZCUSDT": date(2027, 5, 9),
         "ZZDUSDT": None, "ZZEUSDT": None}
    _, v = A.void_data(m, datetime(2027, 7, 1, tzinfo=UTC))
    assert v == []                                         # 2/5 then 1/3: both below half
    m["ZZDUSDT"] = date(2027, 5, 9)
    _, v = A.void_data(m, datetime(2027, 7, 1, tzinfo=UTC))
    assert v == [{"date": "2027-05-09", "missing": 2, "active": 3, "symbols": ["ZZCUSDT", "ZZDUSDT"]}]


# ======================================================================== once-only holdout and cross-plan reuse
def test_the_holdout_is_used_once_across_plans_and_access_states(world, env, tmp_path):
    accb = copy_state(world["accessB0"], str(tmp_path / "accb"))
    rb = A.register(world["B"], world["anchorB"], env["intake"], world["cal"], accb, now=T_REG)
    assert rb["status"] == "REGISTERED"            # B was locked in its own state; nothing opened yet
    assert A.approve(write_approval(str(tmp_path / "apb"), approval(world["B"], rb["registration_sha256"],
                                                                    world["anchorB"])), accb,
                     now=T_APPROVE)["status"] == "APPROVED"
    assert evaluate(env)["status"] == "EVALUATED"                                    # plan A opens it
    assert refused(A.evaluate, world["B"], world["anchorB"], env["intake"], world["cal"], accb, now=T_EVAL) == \
        "HOLDOUT_REUSED"
    late = A.register(world["B"], world["anchorB"], env["intake"], world["cal"],
                      copy_state(world["accessB0"], str(tmp_path / "accb2")), now=T_REG)
    assert codes(late) == ["HOLDOUT_REUSED"]
    led = A.AccessState(accb).ledger()
    assert world["B"] not in led["evaluations"]
    # a direct second opening at the intake is refused too, whatever the record says
    st = MI.IntakeState(env["intake"])
    rec = json.loads(open(st.access_path(MI.status(env["intake"], now=T_EVAL)["holdout_access"]["access_sha256"]),
                          "rb").read())
    rec["plan_sha256"] = world["B"]
    assert refused(st.open_holdout, MI._json_bytes(rec), T_EVAL) == "HOLDOUT_REUSED"


def test_one_plan_per_access_state(world, tmp_path):
    acc = copy_state(world["accessA0"], str(tmp_path / "acc"))
    out = A.lock(write_plan(str(tmp_path / "p"), plan_dict(world, seed=9)), world["intake0"], world["cal"], acc,
                 now=T_LOCK)
    assert codes(out) == ["PLAN_ALREADY_LOCKED"]
    again = A.lock(str(world["root"] / "planA"), world["intake0"], world["cal"], acc, now=T_LOCK)
    assert again["status"] == "ALREADY_LOCKED" and again["anchor_sha256"] == world["anchorA"]


# ======================================================================== replay and interruption
def test_repeats_write_nothing_and_two_independent_runs_are_byte_identical(world, env, tmp_path):
    assert evaluate(env)["status"] == "EVALUATED"
    before = (tree(env["access"]), tree(env["intake"]))
    assert evaluate(env)["status"] == "ALREADY_EVALUATED"
    assert A.register(env["A"], env["anchorA"], env["intake"], env["cal"], env["access"],
                      now=T_EVAL)["status"] == "ALREADY_REGISTERED"
    assert (tree(env["access"]), tree(env["intake"])) == before
    i2, a2 = copy_state(world["intake2"], str(tmp_path / "i2")), copy_state(world["accessA1"], str(tmp_path / "a2"))
    assert evaluate(env, intake=i2, access=a2)["status"] == "EVALUATED"
    for name in ("evaluation.json", "narrow.json", "broad.json"):
        p = os.path.join("evaluations", env["A"], name)
        assert open(os.path.join(env["access"], p), "rb").read() == open(os.path.join(a2, p), "rb").read()


def test_an_interrupted_evaluation_completes_on_retry_with_identical_files(world, env, tmp_path, monkeypatch):
    real = A._write_eval

    def crash(*a, **k):
        raise KeyboardInterrupt("simulated crash after the holdout was opened")
    monkeypatch.setattr(A, "_write_eval", crash)
    with pytest.raises(KeyboardInterrupt):
        evaluate(env)
    assert MI.status(env["intake"], now=T_EVAL)["holdout_access"]["plan_sha256"] == env["A"]
    monkeypatch.setattr(A, "_write_eval", real)
    assert evaluate(env)["status"] == "EVALUATED"                          # the intake says ALREADY_OPENED
    i2, a2 = copy_state(world["intake2"], str(tmp_path / "i2")), copy_state(world["accessA1"], str(tmp_path / "a2"))
    assert evaluate(env, intake=i2, access=a2)["status"] == "EVALUATED"
    p = os.path.join("evaluations", env["A"], "evaluation.json")
    assert open(os.path.join(env["access"], p), "rb").read() == open(os.path.join(a2, p), "rb").read()


def test_holdout_data_changed_after_the_opening_is_refused_on_retry(world, env, tmp_path, monkeypatch):
    monkeypatch.setattr(A, "_write_eval", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        evaluate(env)
    monkeypatch.undo()
    imp(str(tmp_path / "more"), env["intake"], "HOLDOUT", {s: [HOLD[-1] + timedelta(days=1)] for s in NORMAL},
        datetime(2027, 6, 21, 1, tzinfo=UTC), datetime(2027, 6, 21, 2, tzinfo=UTC))
    assert refused(evaluate, env, now=datetime(2027, 6, 21, 3, tzinfo=UTC)) == "HOLDOUT_REUSED"


# ======================================================================== the intake side of the holdout
def test_the_holdout_stays_sealed_except_under_its_access_record(env):
    st = MI.IntakeState(env["intake"])
    assert refused(st.reader().read_series, "HOLDOUT", NORMAL[0]) == "HOLDOUT_SEALED"
    assert refused(st.reader, holdout_access="0" * 64) == "HOLDOUT_SEALED"            # nothing opened yet
    out = evaluate(env)
    sha = out["holdout_access_sha256"]
    assert refused(st.read_series, "HOLDOUT", NORMAL[0]) == "HOLDOUT_SEALED"
    assert refused(st.reader().read_series, "HOLDOUT", NORMAL[0]) == "HOLDOUT_SEALED"
    assert refused(st.reader, holdout_access="1" * 64) == "HOLDOUT_SEALED"
    r = st.reader(holdout_access=sha)
    outside = sorted(set(NORMAL) - set(env["arms"]["broad"]["symbols"]))
    assert outside and refused(r.read_series, "HOLDOUT", outside[0]) == "HOLDOUT_SEALED"
    got = r.read_series("HOLDOUT", env["arms"]["broad"]["symbols"][0])
    rows = RD.csv_to_rows(got["csv"])
    assert len(rows) == H and rows[-1]["created_at"] == PC.day_ms(HOLD_LAST)       # 10 later bars are not served
    assert refused(r.read_series, "CONSUMED", NORMAL[0]) == "ROLE_REFUSED"


def _record(env, **over):
    led = MI.IntakeState(env["intake"]).ledger()
    rec = {"schema": MI.ACCESS_SCHEMA, "opened_by": MI.HOLDOUT_OPENER, "mode": "FIXTURE", "plan_sha256": "a" * 64,
           "registration_sha256": "b" * 64, "approval_sha256": "c" * 64, "anchor_sha256": "d" * 64,
           "window": {"first": "2027-05-01", "last": HOLD_LAST.isoformat()},
           "symbols": {s: led["series"][("HOLDOUT", s)]["fingerprint"] for s in NORMAL[:3]}}
    rec.update(over)
    return rec


@pytest.mark.parametrize("over,code,now", [
    ({"mode": "REAL"}, "REAL_ACCESS_DISABLED", T_EVAL),
    ({"opened_by": "someone"}, "ACCESS_REFUSED", T_EVAL),
    ({"schema": "x"}, "ACCESS_REFUSED", T_EVAL),
    ({"window": {"first": "2027-05-02", "last": "2027-06-09"}}, "ACCESS_REFUSED", T_EVAL),
    ({"symbols": {"BTCUSDT": "e" * 64}}, "ACCESS_REFUSED", T_EVAL),
    ({"symbols": {NORMAL[0]: "e" * 64}}, "INPUT_MISMATCH", T_EVAL),
    ({}, "NOT_YET_ELIGIBLE", DUE - timedelta(seconds=1)),
])
def test_the_intake_re_checks_every_access_record(env, over, code, now):
    st = MI.IntakeState(env["intake"])
    assert refused(st.open_holdout, MI._json_bytes(_record(env, **over)), now) == code
    assert refused(st.open_holdout, b"{not json", T_EVAL) == "ACCESS_REFUSED"
    assert "holdout_access" not in MI.status(env["intake"], now=T_EVAL)


def test_a_tampered_access_record_breaks_the_intake_ledger(env):
    sha = evaluate(env)["holdout_access_sha256"]
    p = MI.IntakeState(env["intake"]).access_path(sha)
    open(p, "ab").write(b" ")
    assert MI.status(env["intake"], now=T_EVAL)["status"] == "INTEGRITY_FAILURE"
    assert refused(MI.IntakeState(env["intake"]).reader) == "STATE_INTEGRITY"


def test_the_intake_policy_and_daily_archive_rules_are_unchanged():
    assert MI.policy_sha256() == "ede835ce9badc94221679b657801c4e5ca22f085223c78085bcc5c4a9c60fc5a"
    assert MI.POLICY["source"]["file_granularity"] == "daily" and MI.POLICY["source"]["interval"] == "1d"
    assert MI.FIXTURE_SYMBOL_PREFIX == CC.FIXTURE_PREFIX and MI.REAL_HOLDOUT_SERVING is False
    assert MI.due_from(date(2027, 6, 9)) == datetime(2027, 6, 17, tzinfo=UTC)


# ======================================================================== plan checks
@pytest.mark.parametrize("change,code", [
    (lambda p: p["gates"]["void_data"].update(missing_share=0.6), "GATES_NOT_DEFAULT"),
    (lambda p: p["gates"].update(min_screen_pairs=5), "GATES_NOT_DEFAULT"),
    (lambda p: p["gates"]["dsr"].update(bar=0.9), "GATES_NOT_DEFAULT"),
    (lambda p: p.update(prepared_by="PENDING: decide"), "PENDING_VALUE"),
    (lambda p: p["protocol"].update(warmup_first="2024-01-01", holdout_first="2024-04-30"), "PROTOCOL_MISMATCH"),
    (lambda p: p["protocol"].update(holdout_bars=366), "PLAN_SCHEMA"),
    (lambda p: p["protocol"].update(holdout_bars=20), "UNDERPOWERED"),
    (lambda p: p["power"].update(effect_per_bar=0.0005), "NO_GO_UNDERPOWERED"),
    (lambda p: p.update(expires_at="2027-06-16T00:00:00+00:00"), "PLAN_SCHEMA"),
    (lambda p: p.update(expires_at="2026-12-01T00:00:00+00:00"), "PLAN_EXPIRED"),
    (lambda p: p["candidates"]["symbols"].update(BTCUSDT="e" * 64) or p["candidates"]["clusters"].update(BTCUSDT=0),
     "PLAN_SCHEMA"),
    (lambda p: p["candidates"]["symbols"].update({NORMAL[0]: "e" * 64}), "INPUT_MISMATCH"),
    (lambda p: p["config"]["screen"].update(volume_lookback_bars=121), "HOLDOUT_LEAKAGE"),
    (lambda p: p["budgets"].update(max_symbols=5), "BUDGET_EXCEEDED"),
    (lambda p: p["budgets"].update(max_cells=100), "BUDGET_EXCEEDED"),
    (lambda p: p["candidates"].update(narrow=4), "PLAN_SCHEMA"),
    (lambda p: p.pop("gates"), "PLAN_SCHEMA"),
])
def test_invalid_plans_are_rejected_at_the_lock_and_write_only_a_rejection(world, tmp_path, change, code):
    p = plan_dict(world)
    change(p)
    acc = str(tmp_path / "acc")
    out = A.lock(write_plan(str(tmp_path / "p"), p), world["intake0"], world["cal"], acc, now=T_LOCK)
    assert out["status"] == "REJECTED" and code in codes(out), out
    assert A.AccessState(acc).ledger()["locks"] == {} and not os.path.exists(os.path.join(acc, "locks"))


def test_a_real_plan_is_refused_at_every_step(world, tmp_path):
    p = plan_dict(world, mode="REAL")
    out = A.lock(write_plan(str(tmp_path / "p"), p), world["intake0"], world["cal"], str(tmp_path / "a"), now=T_LOCK)
    assert "REAL_ACCESS_DISABLED" in codes(out)
    assert A.REAL_ACCESS_ENABLED is False and PC.REAL_CONFIRMATORY_ACCESS is False


def test_the_lock_needs_a_pinned_intake_calibration(world, tmp_path):
    i = str(tmp_path / "i")
    shutil.copytree(world["intake0"], i)
    st = MI.IntakeState(i)
    lines = open(st.journal_path, "rb").read().decode().rstrip("\n").split("\n")
    assert json.loads(lines[-1])["event"] == "CALIBRATION_PINNED"
    open(st.journal_path, "wb").write(("\n".join(lines[:-1]) + "\n").encode())       # the state before the pin
    out = A.lock(write_plan(str(tmp_path / "p"), plan_dict(world)), i, world["cal"], str(tmp_path / "a"), now=T_LOCK)
    assert codes(out) == ["CALIBRATION_NOT_PINNED"]


def test_cal_problems_for_real_plans_need_the_intake_pin_to_be_the_plans_record():
    plan = {"mode": "REAL", "calibration": {"calibration_sha256": "a" * 64}}
    led = {"calibration": {"sha256": "b" * 64}}
    assert [p["code"] for p in A._cal_problems(plan, {"status": {"fee": "CALIBRATED"}}, led)] == ["INPUT_MISMATCH"]
    led["calibration"]["sha256"] = "a" * 64
    assert A._cal_problems(plan, {"status": {"fee": "CALIBRATED"}}, led) == []
    assert [p["code"] for p in A._cal_problems(plan, {"status": {"fee": CC.UNCALIBRATED}}, led)] == ["NOT_ELIGIBLE"]


# ======================================================================== corruption of the access state
@pytest.mark.parametrize("target", ["registration", "approval", "journal", "evaluation"])
def test_tampered_access_state_is_refused(env, target):
    assert evaluate(env)["status"] == "EVALUATED"
    d = env["access"]
    path = {"registration": os.path.join(d, "registrations", env["A"], "registration.json"),
            "approval": os.path.join(d, "approvals", env["A"], A.APPROVAL_NAME),
            "journal": os.path.join(d, "journal.jsonl"),
            "evaluation": os.path.join(d, "evaluations", env["A"], "broad.json")}[target]
    data = open(path, "rb").read()
    open(path, "wb").write(data.replace(b"FIXTURE", b"FIXTURX", 1) if target == "journal" else data + b" ")
    assert refused(evaluate, env) == "STATE_INTEGRITY"
    assert A.status(d, now=T_EVAL)["status"] == "INTEGRITY_FAILURE"


# ======================================================================== D-24, D-17, isolation and the live lock
def test_the_paper_intake_is_the_only_route(env, monkeypatch):
    assert RD.CONFIRMATORY_START is None and RD.ENABLED_ROLES == ("SYNTHETIC",)
    monkeypatch.setattr(RD, "CONFIRMATORY_START", "2027-01-01")
    assert refused(evaluate, env) == "PARALLEL_ROUTE"
    monkeypatch.setattr(RD, "CONFIRMATORY_START", None)
    monkeypatch.setattr(PC, "REAL_CONFIRMATORY_ACCESS", True)
    assert refused(evaluate, env) == "PARALLEL_ROUTE"
    monkeypatch.setattr(PC, "REAL_CONFIRMATORY_ACCESS", False)
    assert evaluate(env)["status"] == "EVALUATED"


def _cli(*args):
    p = subprocess.run([sys.executable, "-m", "core.paper_access", *args], cwd=APP, capture_output=True, text=True,
                       timeout=600, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    return p.returncode, json.loads(p.stdout)


def test_the_command_line_uses_the_real_clock(world, tmp_path):
    acc = str(tmp_path / "acc")
    code, out = _cli("--state-dir", acc, "lock", "--plan", str(world["root"] / "planA"), "--intake-state",
                     world["intake0"], "--calibration-state", world["cal"])
    assert code == 0 and out["status"] == "LOCKED" and out["anchor_sha256"] == hashlib.sha256(
        open(out["anchor_path"], "rb").read()).hexdigest()
    code, out2 = _cli("--state-dir", acc, "register", "--plan", out["plan_sha256"], "--anchor-sha256",
                      out["anchor_sha256"], "--intake-state", world["intake1"], "--calibration-state", world["cal"])
    assert code == 2 and "NOT_YET_ELIGIBLE" in codes(out2)          # today is before 2027-05-01
    code, st = _cli("--state-dir", acc, "status")
    assert code == 0 and st["plans"][out["plan_sha256"]]["registered"] is False and st["rl1_confirmatory_start"] is None
    code, bad = _cli("--state-dir", acc, "evaluate", "--plan", "0" * 64, "--anchor-sha256", "0" * 64,
                     "--intake-state", world["intake2"], "--calibration-state", world["cal"])
    assert code == 2 and codes(bad) == ["NOT_REGISTERED"]


def _imports(path):
    t = ast.parse(open(os.path.join(APP, path), encoding="utf-8").read())
    return [a.name for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names] + \
        [n.module or "" for n in ast.walk(t) if isinstance(n, ast.ImportFrom)]


def test_no_network_trading_scheduler_or_llm_imports():
    names = _imports("core/paper_access.py")
    assert not [n for n in names if n.split(".")[0] in ("socket", "requests", "urllib", "urllib3", "http", "ssl",
                                                       "ccxt", "websocket", "websockets", "subprocess", "asyncio",
                                                       "sched", "threading", "schedule", "apscheduler", "anthropic",
                                                       "openai")]
    assert {n for n in names if n.startswith("core")} <= {"core", "core.research_engine",
                                                          "core.research_engine.jobs"}


def test_loading_the_module_pulls_in_no_live_code():
    p = subprocess.run([sys.executable, "-c", "import json, sys; import core.paper_access; "
                        "print(json.dumps(sorted(sys.modules)))"], cwd=APP, capture_output=True, text=True,
                       timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    loaded = json.loads(p.stdout)
    assert not [m for m in loaded if m.startswith(("core.trade_execution", "core.paper_trader", "core.coinex_client",
                                                   "core.history", "core.live_data", "core.venues", "core.safety",
                                                   "core.dev_estimate", "core.paper_verify"))
                or m.split(".")[0] in ("requests", "urllib3", "ccxt", "websockets", "streamlit")]


def test_only_the_access_module_opens_or_reads_the_holdout_and_nothing_imports_it():
    openers, importers = set(), set()
    for d, dirs, files in os.walk(APP):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            if fn.endswith(".py"):
                rel = os.path.relpath(os.path.join(d, fn), APP).replace(os.sep, "/")
                src = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if rel != "core/market_intake.py" and re.search(r"open_holdout|holdout_access\s*=", src):
                    openers.add(rel)
                if rel != "core/paper_access.py" and re.search(      # import statements, not the opener's name
                        r"^\s*(from\s+core\.paper_access\b|import\s+core\.paper_access\b|from\s+core\s+import[^\n]*"
                        r"\bpaper_access\b)", src, re.M):
                    importers.add(rel)
    assert openers == {"core/paper_access.py"} and importers == set()


def test_frozen_harness_and_live_lock_are_unchanged():
    sha = lambda p: hashlib.sha256(open(os.path.join(APP, p), "rb").read()).hexdigest()   # noqa: E731
    assert sha("core/universe_comparison.py") == "c305b7367127a4b0e1dd2940a916955ac5a4459bf40f31ae5be43ec8ec2b9f19"
    assert sha("core/comparison_verifier.py") == "5b3f8938e49e1647877530a04a99b2a6bd9d3a1875f2897a355a0436c912492d"
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
