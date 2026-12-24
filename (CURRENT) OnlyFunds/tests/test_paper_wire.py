"""Paper-test wiring: fixture-only integration of intake, pinned calibration, evaluator and independent verifier.

All data is generated at test time for fixture symbols (``ZZ…USDT``, seeded random walks), imported through the
intake into temporary folders and calibrated by a FIXTURE calibration. The protocol (120-bar warm-up, then the
holdout) is laid on EXPLORATION dates, since real confirmatory access is disabled. Nothing is fetched.
"""
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from core import cost_calibration as CC
from core import market_intake as MI
from core import paper_contract as PC
from core import paper_verify as PV
from core import paper_wire as PW
from core.research_engine import datasets as RD
from tests.test_market_intake import make_bundle, tree

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTC = timezone.utc
NOW = datetime(2026, 11, 8, 12, tzinfo=UTC)
SYMS = tuple(f"ZZ{c}USDT" for c in "ABCDEFGHIJ")
DAYS = [date(2023, 10, 1) + timedelta(days=i) for i in range(366)]          # .. 2024-09-30
FEE = "FIXTURE: synthetic regular-tier fee schedule for the paper-wire tests; not evidence\n"


def _walks():
    out, mkt = {}, np.random.Generator(np.random.PCG64(99)).normal(0, 0.01, len(DAYS) + 1)
    for i, s in enumerate(SYMS):
        g = np.random.Generator(np.random.PCG64(1000 + i))
        r = 0.6 * mkt + g.normal(0, 0.015 + 0.002 * i, len(DAYS) + 1)
        close = 50.0 * (1 + i) * np.exp(np.cumsum(r))
        vol = 10 ** (4 + 0.25 * i) * np.exp(g.normal(0, 0.3, len(DAYS) + 1))
        u = g.random((len(DAYS) + 1, 2))
        for k, d in enumerate(DAYS):
            o, c = close[k], close[k + 1]
            out[(s, d)] = (o, max(o, c) * (1 + 0.01 * u[k, 0]), min(o, c) * (1 - 0.01 * u[k, 1]), c, vol[k])
    return out


WALK = _walks()


def walk_line(sym, d, scale=1.0):
    o, h, lo, c, v = WALK[(sym, d)]
    o, h, lo, c = (x * scale for x in (o, h, lo, c))
    t = int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp()) * 1000
    f = {"open_time": t, "open": f"{o:.6f}", "high": f"{h:.6f}", "low": f"{lo:.6f}", "close": f"{c:.6f}",
         "volume": f"{v:.4f}", "close_time": t + MI.DAY_MS - 1, "quote_volume": f"{v * c:.4f}", "count": 100,
         "taker_buy_volume": f"{v / 2:.4f}", "taker_buy_quote_volume": f"{v * c / 2:.4f}", "ignore": "0"}
    return ",".join(str(f[k]) for k in MI.ARCHIVE_HEADER.split(","))


def calibrate(root, intake, cal_state, window_end="2023-12-31"):
    os.makedirs(root)
    open(os.path.join(root, "fee_schedule.txt"), "w", newline="\n").write(FEE)
    st = MI.status(intake, now=NOW)
    plan = {"schema": CC.PLAN_SCHEMA, "method": {"id": CC.METHOD["id"], "version": CC.METHOD["version"]},
            "mode": "FIXTURE", "venue": "binance_spot", "quote": "USDT", "fee_basis": "regular_tier",
            "prepared_by": "fixture operator",
            "sample": {"role": "EXPLORATION", "window_end": window_end,
                       "symbols": {s: st["roles"]["EXPLORATION"]["series"][s]["fingerprint"] for s in SYMS}},
            "parameters": {"lookback_bars": 90, "impact_y": 1.0, "spread_floor_tiers": [
                {"min_adv_quote": 1e7, "floor_half_spread": 0.0002}, {"min_adv_quote": 0, "floor_half_spread": 0.001}]},
            "fee_evidence": {"path": "fee_schedule.txt", "sha256": hashlib.sha256(FEE.encode()).hexdigest(),
                             "kind": "regular_tier_fee_schedule_capture", "tier": "regular", "as_of": "2026-11-01",
                             "taker_per_side": 0.001, "maker_per_side": 0.001, "fixture": True},
            "budgets": {"max_symbols": 20, "max_total_bars": 100000, "max_seconds": 60}}
    json.dump(plan, open(os.path.join(root, CC.PLAN_NAME), "w"), indent=1)
    pr = CC.preregister(root, intake, cal_state, now=NOW)
    assert pr["status"] == "PREREGISTERED", pr
    out = CC.run(pr["plan_sha256"], intake, cal_state, now=NOW)
    assert out["status"] == "COMPUTED", out
    return pr["plan_sha256"], out["calibration_sha256"]


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("paper_base")
    intake, cal = str(root / "intake"), str(root / "cal")
    out = MI.import_bundle(make_bundle(str(root / "bundle"), "EXPLORATION", {s: DAYS for s in SYMS}, line=walk_line),
                           intake, now=NOW)
    assert out["status"] == "ACCEPTED", out
    cplan, csha = calibrate(str(root / "calplan"), intake, cal)
    st = MI.status(intake, now=NOW)
    b = {"root": root, "intake": intake, "cal": cal, "cal_plan": cplan, "cal_sha": csha,
         "fps": {s: st["roles"]["EXPLORATION"]["series"][s]["fingerprint"] for s in SYMS}}
    b["trees"] = (tree(intake), tree(cal))
    yield b
    assert (tree(intake), tree(cal)) == b["trees"], "the shared intake and calibration states are only ever read"


@pytest.fixture
def env(base, tmp_path):
    return dict(base, tmp=tmp_path, paper=str(tmp_path / "paper"))


def make_plan(env, name="plan", over=None, **top):
    root = str(env["tmp"] / name)
    os.makedirs(root, exist_ok=True)
    plan = {"schema": PC.PLAN_SCHEMA, "mode": "FIXTURE", "prepared_by": "fixture operator",
            "expires_at": "2027-01-01T00:00:00+00:00",
            "protocol": {"warmup_first": "2024-01-01", "warmup_bars": 120, "holdout_first": "2024-04-30",
                         "holdout_bars": 150},
            "universe": {"symbols": dict(env["fps"]), "clusters": {s: i % 3 for i, s in enumerate(SYMS)},
                         "narrow": 5, "broad": 8},
            "calibration": {"plan_sha256": env["cal_plan"], "calibration_sha256": env["cal_sha"]},
            "config": {"signal": dict(PC.SIGNAL),
                       "screen": {"volume_lookback_bars": 90, "min_listing_age_bars": 120,
                                  "min_median_quote_volume": 100000.0, "excluded_symbols": []},
                       "risk": {"gross_cap": 1.0, "max_weight_per_pair": 0.2, "cluster_cap": 0.5, "beta_cap": 0.9,
                                "beta_lookback_bars": 90, "beta_min_obs": 30, "max_participation": 0.05,
                                "starting_capital": 25000.0},
                       "test": {"bootstrap": {"block_bars": 10, "n_boot": 500, "seed": 7}, "holm_alpha": 0.05,
                                "family": list(PC.FAMILY)}},
            "costs": {"delist_exit_multiplier": 3.0, "stress_multiplier": 2.0},
            "power": {"effect_per_bar": 0.004, "sd_per_bar": 0.01, "alpha": 0.05, "family_size": 3, "power": 0.8,
                      "two_sided": True, "variance_inflation": 1.0},
            "budgets": {"max_symbols": 20, "max_cells": 100000, "max_seconds": 120}}
    plan.update(top)
    if over:
        over(plan)
    json.dump(plan, open(os.path.join(root, PC.PLAN_NAME), "w"), indent=1)
    return root


def codes(out):
    return sorted({p["code"] for p in out["problems"]})


def reg(env, plan=None, intake=None, cal=None, now=NOW):
    return PW.register(plan or make_plan(env), intake or env["intake"], cal or env["cal"], env["paper"], now=now)


def ev(env, sha, intake=None, cal=None, now=NOW):
    return PW.evaluate(sha, intake or env["intake"], cal or env["cal"], env["paper"], now=now)


def ver(env, sha, intake=None, cal=None, anchor=None):
    return PV.verify(sha, intake or env["intake"], cal or env["cal"], env["paper"], expect_plan_sha256=anchor, now=NOW)


def done(env, **kw):
    r = reg(env, **kw)
    assert r["status"] == "REGISTERED", r
    e = ev(env, r["plan_sha256"])
    assert e["status"] == "EVALUATED", e
    return r["plan_sha256"]


# ======================================================================== synthetic success
def test_fixture_flow_registers_evaluates_and_verifies(env):
    r = reg(env)
    assert r["status"] == "REGISTERED" and r["min_holdout_bars"] == 69
    assert len(r["arms"]["narrow"]["symbols"]) == 5 and len(r["arms"]["broad"]["symbols"]) == 8
    e = ev(env, r["plan_sha256"])
    assert e["status"] == "EVALUATED" and e["label"].startswith("FIXTURE_")
    v = ver(env, r["plan_sha256"], anchor=r["plan_sha256"])
    assert v["status"] == "VERIFIED" and v["exit_code"] == 0 and v["failed_checks"] == [], v
    evj = json.load(open(os.path.join(env["paper"], "evaluations", r["plan_sha256"], "evaluation.json")))
    assert all(evj[k] is False for k in PC.FLAGS_FALSE) and evj["evidence"] == PC.LABEL
    assert set(evj["costs"]["status"].values()) == {"UNCALIBRATED_FIXTURE"}
    assert evj["window"]["first_open_ms"] == PC.day_ms(date(2024, 4, 30))
    assert evj["window"]["last_open_ms"] == PC.day_ms(date(2024, 9, 26))
    narrow = json.load(open(os.path.join(env["paper"], "evaluations", r["plan_sha256"], "narrow.json")))
    assert min(narrow["series"]["cost"]) >= 0 and sum(narrow["series"]["cost"]) > 0


def test_costs_are_per_pair_and_applied_in_both_evaluator_and_verifier(env, monkeypatch):
    ca = {"fee": 0.001, "y": 1.0, "hs": np.array([0.001, 0.01]), "sig": np.array([0.02, 0.05]), "delist": 3.0}
    got = PW.side_cost(np.array([0.1, 0.1]), 1e4, np.array([1e6, 1e6]), np.array([0, 1]), ca)
    want = [0.001 + h + 1.0 * s * np.sqrt(0.1 * 1e4 / 1e6) for h, s in ((0.001, 0.02), (0.01, 0.05))]
    assert np.allclose(got, want, rtol=1e-15, atol=0)
    v = PV._cost(np.array([0.1, 0.1]), 1e4, np.array([1e6, 1e6]), np.array([0, 1]), ca)
    assert np.array_equal(got, v)
    # an evaluator that ignored the volatility term would be caught by the independent verifier
    monkeypatch.setattr(PW, "side_cost", lambda t, e, a, c, x: x["fee"] + x["hs"][c] + 0 * t)
    sha = done(env)
    out = ver(env, sha)
    assert out["status"] == "REJECTED_MISMATCH" and {"arm_narrow", "arm_broad", "paired"} <= set(out["failed_checks"])


def test_the_evaluation_reads_intake_data_only_by_pinned_fingerprint(env):
    sha = done(env)
    regj = json.load(open(os.path.join(env["paper"], "plans", sha, "registration.json")))
    assert regj["plan"]["universe"]["symbols"] == env["fps"]
    assert regj["costs"]["calibration_sha256"] == env["cal_sha"]
    assert set(regj["costs"]["half_spread"]) == set(SYMS) and regj["costs"]["fee_per_side"] == 0.001


# ======================================================================== chronology and roles
def test_registration_reads_only_warm_up_bars(env, monkeypatch):
    seen = []
    real = PC.load_rows

    def spy(plan, intake, through):
        seen.append(through)
        return real(plan, intake, through)
    monkeypatch.setattr(PC, "load_rows", spy)
    reg(env)
    assert seen == [date(2024, 4, 29)], "the holdout is not read before evaluation"


def test_decisions_and_screen_ignore_later_bars(env):
    plan = json.load(open(os.path.join(make_plan(env), PC.PLAN_NAME)))
    last = date(2024, 9, 26)
    rows = PC.load_rows(plan, env["intake"], last)
    a = PW.build_panel(plan, rows, last)
    cut = 120 + 60
    close = np.array(a.close)
    close[cut:] *= 1.5
    b = PW.U.Panel(a.symbols, a.clusters, close, np.array(a.qvol), a.start_ms, a.step_ms)
    assert PW.U.screen(a.upto(120), plan["config"]) == PW.U.screen(b.upto(120), plan["config"])
    syms = list(SYMS[:5])
    ca = PW.cost_arrays(a, PC.check_inputs(plan, env["intake"], env["cal"])[1])
    sa = PW.simulate(a, syms, 120, cut, plan["config"], ca)
    sb = PW.simulate(b, syms, 120, cut + 30, plan["config"], ca)
    assert np.array_equal(sa["exposure"], sb["exposure"][:cut - 120])
    assert np.array_equal(sa["gross"][:-1], sb["gross"][:cut - 121])


@pytest.mark.parametrize("over,code", [
    (lambda p: p["protocol"].update(holdout_first="2024-04-20"), "HOLDOUT_LEAKAGE"),
    (lambda p: p["protocol"].update(holdout_first="2024-05-10"), "HOLDOUT_LEAKAGE"),
    (lambda p: p["config"]["screen"].update(volume_lookback_bars=150), "HOLDOUT_LEAKAGE"),
    (lambda p: p["config"]["risk"].update(beta_lookback_bars=150), "HOLDOUT_LEAKAGE"),
    (lambda p: p["protocol"].update(warmup_bars=90), "PROTOCOL_MISMATCH"),
    (lambda p: p["protocol"].update(holdout_bars=400), "PROTOCOL_MISMATCH"),
])
def test_holdout_leakage_and_protocol_changes_are_refused(env, over, code):
    out = reg(env, make_plan(env, over=over))
    assert out["status"] == "REJECTED" and code in codes(out), codes(out)


def test_calibration_data_overlapping_the_warm_up_is_leakage(env):
    plan = make_plan(env, protocol={"warmup_first": "2023-12-01", "warmup_bars": 120, "holdout_first": "2024-03-30",
                                    "holdout_bars": 150})
    out = reg(env, plan)
    assert out["status"] == "REJECTED" and "HOLDOUT_LEAKAGE" in codes(out)
    assert any("calibration data ends 2023-12-31" in p["detail"] for p in out["problems"])


def test_real_confirmatory_access_is_disabled(env):
    assert PC.REAL_CONFIRMATORY_ACCESS is False
    out = reg(env, make_plan(env, mode="REAL"))
    assert out["status"] == "REJECTED" and {"REAL_ACCESS_DISABLED", "PROTOCOL_MISMATCH"} <= set(codes(out))
    approved = {"warmup_first": "2027-01-01", "warmup_bars": 120, "holdout_first": "2027-05-01", "holdout_bars": 150}
    out = reg(env, make_plan(env, "real2", mode="REAL", protocol=approved))
    assert codes(out) == ["REAL_ACCESS_DISABLED"]
    assert all(g in out["problems"][0]["detail"] for g in PC.REAL_ACCESS_GATES)
    assert MI.WARMUP_BARS == 120 and PC.APPROVED == {"warmup_first": "2027-01-01", "warmup_bars": 120,
                                                     "holdout_first": "2027-05-01"}


# ======================================================================== insufficient inputs and budgets
def test_insufficient_holdout_bars_are_refused_at_evaluation(env):
    r = reg(env, make_plan(env, over=lambda p: p["protocol"].update(holdout_bars=200)))
    assert r["status"] == "REGISTERED", r                    # the holdout is prospective: not read at registration
    out = ev(env, r["plan_sha256"])
    assert out["status"] == "REJECTED" and codes(out) == ["INSUFFICIENT_BARS"]
    assert not os.path.exists(os.path.join(env["paper"], "evaluations"))


@pytest.mark.parametrize("over,code", [
    (lambda p: p["protocol"].update(holdout_bars=50), "UNDERPOWERED"),
    (lambda p: p["config"]["screen"].update(min_median_quote_volume=1e12), "INSUFFICIENT_PAIRS"),
    (lambda p: p["budgets"].update(max_cells=1000), "BUDGET_EXCEEDED"),
    (lambda p: p["budgets"].update(max_symbols=3), "BUDGET_EXCEEDED"),
    (lambda p: p["universe"].update(narrow=4), "PLAN_SCHEMA"),
    (lambda p: p.pop("budgets"), "PLAN_SCHEMA"),
    (lambda p: p["universe"]["symbols"].update(BTCUSDT="0" * 64), "PLAN_SCHEMA"),
])
def test_incomplete_underpowered_or_over_budget_plans_are_refused(env, over, code):
    out = reg(env, make_plan(env, over=over))
    assert out["status"] == "REJECTED" and code in codes(out), codes(out)
    assert not os.path.exists(os.path.join(env["paper"], "plans"))


def test_an_unregistered_plan_cannot_be_evaluated(env):
    out = ev(env, "e" * 64)
    assert out["status"] == "REJECTED" and codes(out) == ["NOT_REGISTERED"]


# ======================================================================== changed inputs and expiry
def test_changed_data_after_registration_is_refused(env):
    intake = str(env["tmp"] / "intake_copy")
    shutil.copytree(env["intake"], intake)
    r = reg(env, intake=intake)
    extra = make_bundle(str(env["tmp"] / "more"), "EXPLORATION", {s: [date(2024, 10, 1)] for s in SYMS},
                        line=lambda s, d: walk_line(s, date(2024, 9, 30)).replace(
                            str(PC.day_ms(date(2024, 9, 30))), str(PC.day_ms(d))).replace(
                            str(PC.day_ms(date(2024, 9, 30)) + MI.DAY_MS - 1), str(PC.day_ms(d) + MI.DAY_MS - 1)))
    assert MI.import_bundle(extra, intake, now=NOW)["status"] == "ACCEPTED"
    out = ev(env, r["plan_sha256"], intake=intake)
    assert out["status"] == "REJECTED" and codes(out) == ["INPUT_MISMATCH"]


def test_a_wrong_or_changed_cost_pin_is_refused(env):
    out = reg(env, make_plan(env, over=lambda p: p["calibration"].update(calibration_sha256="1" * 64)))
    assert out["status"] == "REJECTED" and "INPUT_MISMATCH" in codes(out)
    cal = str(env["tmp"] / "cal_copy")
    shutil.copytree(env["cal"], cal)
    r = reg(env, cal=cal)
    rec = os.path.join(cal, "runs", env["cal_plan"], "calibration", MI.CALIBRATION_NAME)
    open(rec, "ab").write(b" ")
    with pytest.raises(PC.Refusal) as e:
        ev(env, r["plan_sha256"], cal=cal)
    assert e.value.code == "STATE_INTEGRITY"


def test_expired_plans_are_refused(env):
    out = reg(env, make_plan(env, expires_at="2026-11-01T00:00:00+00:00"))
    assert out["status"] == "REJECTED" and codes(out) == ["PLAN_EXPIRED"]
    r = reg(env, make_plan(env, "p2", expires_at="2026-11-09T00:00:00+00:00"))
    assert r["status"] == "REGISTERED"
    out = ev(env, r["plan_sha256"], now=datetime(2026, 11, 10, tzinfo=UTC))
    assert out["status"] == "REJECTED" and codes(out) == ["PLAN_EXPIRED"]


def test_changed_evaluator_source_refuses_the_evaluation(env, monkeypatch):
    r = reg(env)
    real = PC.source_hashes
    monkeypatch.setattr(PC, "source_hashes", lambda files: dict(real(files), **{"core/paper_wire.py": "0" * 64}))
    with pytest.raises(PC.Refusal) as e:
        ev(env, r["plan_sha256"])
    assert e.value.code == "METHOD_SOURCE_CHANGED"


# ======================================================================== single evaluation, restart and repeat
def test_repeats_write_nothing_and_rejections_are_recorded_once(env):
    plan = make_plan(env)
    r = reg(env, plan)
    t0 = tree(env["paper"])
    assert reg(env, plan)["status"] == "ALREADY_REGISTERED" and tree(env["paper"]) == t0
    e = ev(env, r["plan_sha256"])
    t1 = tree(env["paper"])
    again = ev(env, r["plan_sha256"], now=NOW + timedelta(days=1))
    assert again["status"] == "ALREADY_EVALUATED" and again["label"] == e["label"] and tree(env["paper"]) == t1
    bad = "d" * 64
    ev(env, bad)
    t2 = tree(env["paper"])
    assert ev(env, bad)["rejection_recorded"] == "identical rejection already recorded" and tree(env["paper"]) == t2


def test_an_interrupted_evaluation_completes_with_identical_files(env, monkeypatch, tmp_path):
    r = reg(env)
    real = PC.PaperState._append

    def crash(self, event, now, **data):
        if event == "EVALUATED":
            raise KeyboardInterrupt("simulated crash before the commit line")
        return real(self, event, now, **data)
    monkeypatch.setattr(PC.PaperState, "_append", crash)
    with pytest.raises(KeyboardInterrupt):
        ev(env, r["plan_sha256"])
    monkeypatch.setattr(PC.PaperState, "_append", real)
    assert PW.status(env["paper"], now=NOW)["plans"][r["plan_sha256"]]["evaluated"] is False
    assert ev(env, r["plan_sha256"])["status"] == "EVALUATED"
    clean = dict(env, paper=str(tmp_path / "clean"))
    done(clean)
    a, b = tree(os.path.join(env["paper"], "evaluations")), tree(os.path.join(clean["paper"], "evaluations"))
    assert a == b
    assert ver(env, r["plan_sha256"])["status"] == "VERIFIED"


# ======================================================================== tampering and the verifier
def test_the_verifier_is_read_only(env):
    sha = done(env)
    before = (tree(env["paper"]), tree(env["intake"]), tree(env["cal"]))
    assert ver(env, sha)["status"] == "VERIFIED"
    assert (tree(env["paper"]), tree(env["intake"]), tree(env["cal"])) == before


def test_tampered_outputs_or_journal_are_refused(env):
    sha = done(env)
    p = os.path.join(env["paper"], "evaluations", sha, "narrow.json")
    data = open(p, "rb").read()
    open(p, "wb").write(data.replace(b'"n_bars": 150', b'"n_bars": 151', 1))
    out = ver(env, sha)
    assert out["status"] == "REFUSED" and out["exit_code"] == 15
    open(p, "wb").write(data)
    assert ver(env, sha)["status"] == "VERIFIED"
    j = os.path.join(env["paper"], "journal.jsonl")
    lines = open(j, "rb").read().split(b"\n")
    lines[0] = lines[0].replace(b'"mode":"FIXTURE"', b'"mode":"REAL"')
    open(j, "wb").write(b"\n".join(lines))
    assert ver(env, sha)["status"] == "REFUSED"


def test_a_consistent_forgery_is_caught_by_recomputation(env):
    """Rewrite an outcome AND re-seal the journal chain: only recomputation from pinned inputs catches it."""
    sha = done(env)
    d = os.path.join(env["paper"], "evaluations", sha)
    o = json.load(open(os.path.join(d, "broad.json")))
    o["series"]["net"][0] += 0.01
    o["series"]["gross"][0] += 0.01
    o["series_sha256"] = hashlib.sha256(json.dumps(o["series"], sort_keys=True).encode()).hexdigest()
    e = json.load(open(os.path.join(d, "evaluation.json")))
    e["arms"]["broad"]["series_sha256"] = o["series_sha256"]
    files = {"broad.json": MI._json_bytes(o), "evaluation.json": MI._json_bytes(e)}
    for name, data in files.items():
        open(os.path.join(d, name), "wb").write(data)
    j = os.path.join(env["paper"], "journal.jsonl")
    events = [json.loads(x) for x in open(j, encoding="utf-8").read().splitlines()]
    out, prev = [], "0" * 64
    for x in events:
        if x["event"] == "EVALUATED":
            x["files"].update({k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
        x["prev_sha256"] = prev
        line = json.dumps(x, sort_keys=True, separators=(",", ":"))
        prev = hashlib.sha256(line.encode()).hexdigest()
        out.append(line)
    open(j, "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
    v = ver(env, sha)
    assert v["status"] == "REJECTED_MISMATCH" and "arm_broad" in v["failed_checks"]


def test_a_wrong_external_anchor_is_rejected(env):
    sha = done(env)
    v = ver(env, sha, anchor="a" * 64)
    assert v["status"] == "REJECTED_MISMATCH" and v["failed_checks"] == ["plan_hash"]


# ======================================================================== command line
def _cli(mod, *args):
    return subprocess.run([sys.executable, "-m", mod, *args], cwd=APP, capture_output=True, text=True, timeout=300,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def test_the_command_line_runs_the_fixture_flow(env):
    plan = make_plan(env)
    S, C, P = env["intake"], env["cal"], env["paper"]
    p = _cli("core.paper_wire", "--state-dir", P, "register", "--plan", plan, "--intake-state", S,
             "--calibration-state", C)
    j = json.loads(p.stdout)
    assert p.returncode == 0 and j["status"] == "REGISTERED", p.stdout
    sha = j["plan_sha256"]
    p = _cli("core.paper_wire", "--state-dir", P, "evaluate", "--plan", sha, "--intake-state", S,
             "--calibration-state", C)
    assert p.returncode == 0 and json.loads(p.stdout)["status"] == "EVALUATED"
    p = _cli("core.paper_wire", "--state-dir", P, "evaluate", "--plan", sha, "--intake-state", S,
             "--calibration-state", C)
    assert p.returncode == 0 and json.loads(p.stdout)["status"] == "ALREADY_EVALUATED"
    p = _cli("core.paper_verify", "--state-dir", P, "verify", "--plan", sha, "--intake-state", S,
             "--calibration-state", C, "--expect-plan-sha256", sha)
    assert p.returncode == 0 and json.loads(p.stdout)["status"] == "VERIFIED"
    p = _cli("core.paper_wire", "--state-dir", P, "status")
    assert p.returncode == 0 and json.loads(p.stdout)["real_confirmatory_access"] is False
    p = _cli("core.paper_wire", "--state-dir", os.path.join(APP, "state", "shadow", "x"), "status")
    assert p.returncode == 15


# ======================================================================== isolation
def _imports(path):
    t = ast.parse(open(os.path.join(APP, path), encoding="utf-8").read())
    return [a.name for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names] + \
        [n.module or "" for n in ast.walk(t) if isinstance(n, ast.ImportFrom)]


@pytest.mark.parametrize("path", ["core/paper_wire.py", "core/paper_verify.py", "core/paper_contract.py"])
def test_no_network_trading_scheduler_or_llm_imports(path):
    names = _imports(path)
    assert not [n for n in names if n.split(".")[0] in ("socket", "requests", "urllib", "urllib3", "http", "ssl",
                                                       "ccxt", "websocket", "websockets", "subprocess", "asyncio",
                                                       "sched", "threading", "anthropic", "openai")]


def test_the_verifier_loads_neither_the_evaluator_nor_the_harness_nor_the_stats_library():
    p = subprocess.run([sys.executable, "-c", "import json, sys; import core.paper_verify; "
                        "print(json.dumps(sorted(sys.modules)))"], cwd=APP, capture_output=True, text=True,
                       timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    loaded = json.loads(p.stdout)
    assert not [m for m in loaded if m.startswith(("core.paper_wire", "core.universe_comparison", "core.stats",
                                                   "core.trade_execution", "core.paper_trader", "core.coinex_client",
                                                   "core.history", "core.live_data", "core.venues", "core.safety"))
                or m.split(".")[0] in ("requests", "urllib3", "ccxt", "websockets", "streamlit")]


def test_loading_the_evaluator_pulls_in_no_live_code():
    p = subprocess.run([sys.executable, "-c", "import json, sys; import core.paper_wire; "
                        "print(json.dumps(sorted(sys.modules)))"], cwd=APP, capture_output=True, text=True,
                       timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    loaded = json.loads(p.stdout)
    assert not [m for m in loaded if m.startswith(("core.trade_execution", "core.paper_trader", "core.coinex_client",
                                                   "core.history", "core.live_data", "core.venues", "core.safety",
                                                   "core.comparison_verifier", "core.paper_verify"))
                or m.split(".")[0] in ("requests", "urllib3", "ccxt", "websockets", "streamlit")]


def test_nothing_outside_the_tests_imports_the_paper_modules():
    # approved (P3 DEV-ESTIMATE): the offline DEV estimate reuses the input contract's rule keys and the evaluator's
    # per-pair cost simulation unchanged
    # approved (P4 ACCESS-PREP): the two-phase paper plan reuses the input contract and the evaluator unchanged
    # approved (P5A): the two-phase verifier reuses the input contract and the single-phase verifier's cost path
    allowed = {"paper_contract": {"core/paper_wire.py", "core/paper_verify.py", "core/dev_estimate.py",
                                  "core/paper_access.py", "core/paper_access_verify.py"},
               "paper_wire": {"core/dev_estimate.py", "core/paper_access.py"},
               "paper_verify": {"core/paper_access_verify.py"}}
    hits = {k: set() for k in allowed}
    for d, dirs, files in os.walk(APP):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            rel = os.path.relpath(os.path.join(d, fn), APP).replace(os.sep, "/")
            if fn.endswith(".py"):
                src = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                for mod in allowed:
                    pat = r"\bcore\." + mod + r"\b|from core import[^\n]*\b" + mod + r"\b"
                    if rel != f"core/{mod}.py" and re.search(pat, src):
                        hits[mod].add(rel)
    assert hits == allowed


def test_existing_synthetic_harness_and_verifier_are_unchanged_and_rl1_gates_closed():
    sha = lambda p: hashlib.sha256(open(os.path.join(APP, p), "rb").read()).hexdigest()   # noqa: E731
    assert sha("core/universe_comparison.py") == "c305b7367127a4b0e1dd2940a916955ac5a4459bf40f31ae5be43ec8ec2b9f19"
    assert sha("core/comparison_verifier.py") == "5b3f8938e49e1647877530a04a99b2a6bd9d3a1875f2897a355a0436c912492d"
    assert RD.CONFIRMATORY_START is None and RD.ENABLED_ROLES == ("SYNTHETIC",)


def test_live_trading_is_still_locked():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
