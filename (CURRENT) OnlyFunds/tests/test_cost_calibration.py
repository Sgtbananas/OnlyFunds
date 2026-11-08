"""Offline cost calibration: fixture inputs and isolated state only.

All market data here is generated at test time for fixture symbols (``ZZ…USDT``) and imported through the intake
into temporary folders. All fee evidence is a fixture file containing the ``FIXTURE`` marker. No REAL plan is run:
REAL-mode tests check only refusals, the one-REAL-plan rule and that a REAL record would match the intake's format.
"""
import ast
import copy
import hashlib
import json
import math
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
from core.research_engine import datasets as RD
from tests.test_market_intake import make_bundle, tree

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTC = timezone.utc
NOW = datetime(2026, 11, 8, 12, tzinfo=UTC)
DAYS = [date(2024, 12, 31) - timedelta(days=i) for i in range(119, -1, -1)]     # 2024-09-03 .. 2024-12-31
SYMS = ("ZZAUSDT", "ZZBUSDT")
FEE_TEXT = "FIXTURE: synthetic regular-tier fee schedule for tests; not evidence of any real fee\n"
TIERS = [{"min_adv_quote": 1e8, "floor_half_spread": 0.0002}, {"min_adv_quote": 1e6, "floor_half_spread": 0.0008},
         {"min_adv_quote": 0, "floor_half_spread": 0.0025}]


@pytest.fixture(scope="module")
def base_intake(tmp_path_factory):
    root = tmp_path_factory.mktemp("base")
    out = MI.import_bundle(make_bundle(str(root / "bundle"), "EXPLORATION", {s: DAYS for s in SYMS}),
                           str(root / "intake"), now=NOW)
    assert out["status"] == "ACCEPTED", out
    return root


@pytest.fixture
def env(tmp_path, base_intake):
    """A private copy of one imported fixture intake (2 fixture symbols x 120 EXPLORATION days)."""
    shutil.copytree(str(base_intake / "intake"), str(tmp_path / "intake"))
    shutil.copytree(str(base_intake / "bundle"), str(tmp_path / "bundle"))
    return {"tmp": tmp_path, "intake": str(tmp_path / "intake"), "cal": str(tmp_path / "cal")}


def fingerprints(intake, syms=SYMS):
    st = MI.status(intake, now=NOW)
    return {s: st["roles"]["EXPLORATION"]["series"][s]["fingerprint"] for s in syms}


def make_plan(env, name="plan", mode="FIXTURE", fee_text=FEE_TEXT, syms=SYMS, over=None, fee_over=None):
    root = str(env["tmp"] / name)
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "fee_schedule.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(fee_text)
    fe = {"path": "fee_schedule.txt", "sha256": hashlib.sha256(fee_text.encode()).hexdigest(),
          "kind": "regular_tier_fee_schedule_capture", "tier": "regular", "as_of": "2026-11-01",
          "taker_per_side": 0.001, "maker_per_side": 0.001, "fixture": mode == "FIXTURE"}
    fe.update(fee_over or {})
    plan = {"schema": CC.PLAN_SCHEMA, "method": {"id": CC.METHOD["id"], "version": CC.METHOD["version"]},
            "mode": mode, "venue": "binance_spot", "quote": "USDT", "fee_basis": "regular_tier",
            "prepared_by": "fixture operator",
            "sample": {"role": "EXPLORATION", "window_end": "2024-12-31", "symbols": fingerprints(env["intake"], syms)
                       if all(s.startswith("ZZ") for s in syms) else {s: "0" * 64 for s in syms}},
            "parameters": {"lookback_bars": 90, "impact_y": 1.0, "spread_floor_tiers": copy.deepcopy(TIERS)},
            "fee_evidence": fe, "budgets": {"max_symbols": 10, "max_total_bars": 10_000, "max_seconds": 60}}
    if over:
        over(plan)
    with open(os.path.join(root, CC.PLAN_NAME), "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=1)
    return root


def codes(out):
    return sorted({p["code"] for p in out["problems"]})


def prereg(env, plan, now=NOW):
    return CC.preregister(plan, env["intake"], env["cal"], now=now)


def computed(env, **kw):
    pr = prereg(env, make_plan(env, **kw))
    assert pr["status"] == "PREREGISTERED", pr
    out = CC.run(pr["plan_sha256"], env["intake"], env["cal"], now=NOW)
    assert out["status"] == "COMPUTED", out
    return pr["plan_sha256"], out


# ======================================================================== the estimators
def test_the_spread_estimator_recovers_a_known_half_spread():
    # close always at the high and a constant high/low range: (c - eta) = d every bar, so the half-spread is d
    hi, lo = 101.0, 99.0
    rows = [{"created_at": i * MI.DAY_MS, "open": 100.0, "high": hi, "low": lo, "close": hi,
             "volume": 1000.0 + i} for i in range(91)]
    tiers = [{"min_adv_quote": 0, "floor_half_spread": 1e-9}]
    r = CC.calibrate_pair(rows, 90, tiers, 1.0)
    assert math.isclose(r["half_spread_raw"], (math.log(hi) - math.log(lo)) / 2, rel_tol=1e-12)
    assert r["floored"] is False and r["bars_used"] == 91


def test_negative_covariance_gives_zero_and_the_tier_floor_applies():
    rows = []
    for i in range(91):    # the close stays at 100 while the range shifts below / above it: the product is negative
        hi, lo = (100.0, 98.0) if i % 2 else (102.0, 100.0)
        rows.append({"created_at": i * MI.DAY_MS, "open": 100.0, "high": hi, "low": lo, "close": 100.0,
                     "volume": 10.0})
    r = CC.calibrate_pair(rows, 90, TIERS, 1.0)
    assert r["half_spread_raw"] == 0.0 and r["floored"] is True and r["half_spread"] == 0.0025
    r2 = CC.calibrate_pair([dict(x, volume=1e5) for x in rows], 90, TIERS, 1.0)
    assert r2["adv_quote"] == 1e7 and r2["half_spread"] == 0.0008, "tier chosen by ADV = median close * volume"


def test_impact_inputs_match_an_independent_numpy_computation(env):
    sha, _ = computed(env)
    rows = RD.csv_to_rows(MI.IntakeState(env["intake"]).read_series("EXPLORATION", "ZZAUSDT")["csv"])[-91:]
    close = np.array([r["close"] for r in rows])
    vol = np.array([r["volume"] for r in rows])
    rep = json.load(open(os.path.join(env["cal"], "runs", sha, "report.json")))
    p = rep["pairs"]["ZZAUSDT"]
    sigma = np.std(np.diff(np.log(close)), ddof=1)
    adv = np.median(close[1:] * vol[1:])
    assert math.isclose(p["sigma_daily"], sigma, rel_tol=1e-12) and math.isclose(p["adv_quote"], adv, rel_tol=1e-12)
    assert math.isclose(p["impact_coef_per_sqrt_quote"], 1.0 * sigma / math.sqrt(adv), rel_tol=1e-12)
    c, eta = np.log(close), (np.log([r["high"] for r in rows]) + np.log([r["low"] for r in rows])) / 2
    raw = math.sqrt(max(0.0, 4 * np.mean((c[:-1] - eta[:-1]) * (c[:-1] - eta[1:])))) / 2
    assert math.isclose(p["half_spread_raw"], raw, rel_tol=1e-9, abs_tol=1e-15)


# ======================================================================== fixture end to end
def test_fixture_calibration_is_labelled_uncalibrated_and_the_intake_refuses_it(env):
    sha, out = computed(env)
    assert out["mode"] == "FIXTURE" and "UNCALIBRATED_FIXTURE" in out["label"]
    folder = out["calibration_folder"]
    rec = json.load(open(os.path.join(folder, MI.CALIBRATION_NAME)))
    assert {c["status"] for c in rec["components"].values()} == {"UNCALIBRATED_FIXTURE"}
    assert set(rec["components"]["spread"]["parameters"]) == set(SYMS)
    assert rec["components"]["spread"]["data_role"] == "EXPLORATION"
    assert rec["components"]["spread"]["data_window"] == ["2024-10-02", "2024-12-31"]
    rep = json.load(open(os.path.join(env["cal"], "runs", sha, "report.json")))
    assert rep["eligible_for_real_evaluation"] is False and rep["budget_use"] == {"symbols": 2, "bars": 182}
    pin = MI.pin_calibration(folder, env["intake"], now=NOW)
    assert pin["status"] == "REJECTED" and "CALIBRATION_NOT_CALIBRATED" in codes(pin)
    assert MI.status(env["intake"], now=NOW)["calibration"]["pinned"] is False


def test_preregistration_pins_method_sources_sample_and_evidence_before_computing(env):
    pr = prereg(env, make_plan(env))
    reg = json.load(open(os.path.join(env["cal"], "plans", pr["plan_sha256"], "registration.json")))
    assert reg["method_source_sha256"] == CC.method_source_hashes()
    assert set(reg["method_source_sha256"]) == set(CC.METHOD_SOURCES)
    assert reg["sample"]["symbols"] == fingerprints(env["intake"])
    assert reg["fee_evidence"]["sha256"] == hashlib.sha256(FEE_TEXT.encode()).hexdigest()
    assert reg["intake_policy_sha256"] == MI.policy_sha256() and reg["eligible_for_real_evaluation"] is False
    assert not os.path.exists(os.path.join(env["cal"], "runs")), "nothing is computed at preregistration"


def test_repeats_write_nothing_and_rejections_are_recorded_once(env):
    plan = make_plan(env)
    pr = prereg(env, plan)
    t0 = tree(env["cal"])
    assert prereg(env, plan)["status"] == "ALREADY_PREREGISTERED" and tree(env["cal"]) == t0
    out = CC.run(pr["plan_sha256"], env["intake"], env["cal"], now=NOW)
    t1 = tree(env["cal"])
    again = CC.run(pr["plan_sha256"], env["intake"], env["cal"], now=NOW + timedelta(days=1))
    assert again["status"] == "ALREADY_COMPUTED" and again["calibration_sha256"] == out["calibration_sha256"]
    assert tree(env["cal"]) == t1
    r1 = CC.run("f" * 64, env["intake"], env["cal"], now=NOW)
    t2 = tree(env["cal"])
    r2 = CC.run("f" * 64, env["intake"], env["cal"], now=NOW)
    assert r1["status"] == r2["status"] == "REJECTED" and codes(r1) == ["NOT_PREREGISTERED"]
    assert r2["rejection_recorded"] == "identical rejection already recorded" and tree(env["cal"]) == t2


def test_the_same_inputs_give_byte_identical_outputs(env):
    plan = make_plan(env)
    outs = []
    for name in ("c1", "c2"):
        d = str(env["tmp"] / name)
        pr = CC.preregister(plan, env["intake"], d, now=NOW)
        CC.run(pr["plan_sha256"], env["intake"], d, now=NOW + timedelta(hours=len(outs)))
        t = tree(d)
        t.pop("journal.jsonl")
        outs.append(t)
    assert outs[0] == outs[1]


def test_an_interrupted_run_completes_on_retry(env, monkeypatch):
    pr = prereg(env, make_plan(env))
    real = CC.CalibrationState._append

    def crash(self, event, now, **data):
        if event == "RUN_COMPLETED":
            raise KeyboardInterrupt("simulated crash before the commit line")
        return real(self, event, now, **data)
    monkeypatch.setattr(CC.CalibrationState, "_append", crash)
    with pytest.raises(KeyboardInterrupt):
        CC.run(pr["plan_sha256"], env["intake"], env["cal"], now=NOW)
    monkeypatch.setattr(CC.CalibrationState, "_append", real)
    out = CC.run(pr["plan_sha256"], env["intake"], env["cal"], now=NOW)
    assert out["status"] == "COMPUTED"


# ======================================================================== refusals
def test_a_run_needs_a_preregistered_plan(env):
    out = CC.run("a" * 64, env["intake"], env["cal"], now=NOW)
    assert out["status"] == "REJECTED" and codes(out) == ["NOT_PREREGISTERED"]


@pytest.mark.parametrize("role", ["WARMUP", "HOLDOUT", "CONSUMED", "SYNTHETIC"])
def test_only_exploration_samples_are_accepted(env, role):
    out = prereg(env, make_plan(env, over=lambda p: p["sample"].update(role=role)))
    assert out["status"] == "REJECTED" and "ROLE_REFUSED" in codes(out)


def test_the_window_may_not_reach_past_exploration(env):
    out = prereg(env, make_plan(env, over=lambda p: p["sample"].update(window_end="2025-01-15")))
    assert "ROLE_REFUSED" in codes(out)


def test_a_series_that_changed_after_preregistration_is_refused(env):
    intake = str(env["tmp"] / "intake2")
    MI.import_bundle(make_bundle(str(env["tmp"] / "b1"), "EXPLORATION", {s: DAYS[:110] for s in SYMS}), intake,
                     now=NOW)
    env2 = dict(env, intake=intake)
    plan = make_plan(env2, over=lambda p: p["sample"].update(window_end=DAYS[109].isoformat()))
    pr = prereg(env2, plan)
    assert pr["status"] == "PREREGISTERED", pr
    MI.import_bundle(make_bundle(str(env["tmp"] / "b2"), "EXPLORATION", {s: DAYS[110:] for s in SYMS}), intake,
                     now=NOW)
    out = CC.run(pr["plan_sha256"], intake, env["cal"], now=NOW)
    assert out["status"] == "REJECTED" and "INPUT_MISMATCH" in codes(out)


@pytest.mark.parametrize("case,code", [
    ("missing_symbol", "INPUT_MISSING"), ("bad_fingerprint", "INPUT_MISMATCH"), ("fee_sha", "INPUT_MISMATCH"),
    ("fee_missing", "INPUT_MISSING"), ("fee_unlisted", "UNLISTED_FILE"), ("method", "METHOD_MISMATCH"),
    ("fee_kind", "FEE_EVIDENCE"), ("fee_value", "FEE_EVIDENCE"), ("no_marker", "FEE_EVIDENCE"),
    ("non_fixture_symbol", "PLAN_SCHEMA"), ("tiers", "PLAN_SCHEMA"), ("budget", "PLAN_SCHEMA"),
    ("unknown_key", "PLAN_SCHEMA"), ("fee_path", "UNSAFE_PATH"), ("future_fee", "FEE_EVIDENCE"),
])
def test_missing_or_mismatched_inputs_are_refused(env, case, code):
    kw = {}
    if case == "missing_symbol":
        kw["over"] = lambda p: p["sample"]["symbols"].update(ZZQUSDT="1" * 64)
    elif case == "bad_fingerprint":
        kw["over"] = lambda p: p["sample"]["symbols"].update(ZZAUSDT="1" * 64)
    elif case == "fee_sha":
        kw["fee_over"] = {"sha256": "2" * 64}
    elif case == "fee_missing":
        kw["fee_over"] = {"path": "absent.txt"}
    elif case == "method":
        kw["over"] = lambda p: p.update(method={"id": CC.METHOD["id"], "version": 2})
    elif case == "fee_kind":
        kw["fee_over"] = {"tier": "vip1"}
    elif case == "fee_value":
        kw["fee_over"] = {"taker_per_side": 0}
    elif case == "no_marker":
        kw["fee_text"] = "a fee schedule without the marker\n"
    elif case == "non_fixture_symbol":
        kw["over"] = lambda p: p["sample"]["symbols"].update(BTCUSDT="1" * 64)
    elif case == "tiers":
        kw["over"] = lambda p: p["parameters"].update(spread_floor_tiers=[{"min_adv_quote": 5,
                                                                           "floor_half_spread": 0.001}])
    elif case == "budget":
        kw["over"] = lambda p: p["budgets"].update(max_symbols=0)
    elif case == "unknown_key":
        kw["over"] = lambda p: p.update(extra=1)
    elif case == "fee_path":
        kw["fee_over"] = {"path": "../fee_schedule.txt"}
    elif case == "future_fee":
        kw["fee_over"] = {"as_of": "2027-01-01"}
    plan = make_plan(env, **kw)
    if case == "fee_unlisted":
        open(os.path.join(plan, "notes.txt"), "w").write("not listed")
    out = prereg(env, plan)
    assert out["status"] == "REJECTED" and code in codes(out), codes(out)
    assert not os.path.exists(os.path.join(env["cal"], "plans"))


def test_real_mode_refuses_fixture_evidence_and_fixture_symbols(env):
    out = prereg(env, make_plan(env, mode="REAL"))
    assert out["status"] == "REJECTED" and "NOT_ELIGIBLE" in codes(out)
    details = " ".join(p["detail"] for p in out["problems"])
    assert "fixture symbol" in details and "marked FIXTURE" in details
    out = prereg(env, make_plan(env, "p2", mode="REAL", fee_over={"fixture": True}))
    assert any("fixture must be true in FIXTURE mode and false in REAL mode" in p["detail"] for p in out["problems"])


def test_real_mode_needs_an_intake_state_that_passes_a_full_verify(env):
    sha = json.load(open(os.path.join(env["tmp"], "bundle", MI.MANIFEST_NAME)))["files"][0]["sha256"]
    open(os.path.join(env["intake"], "raw", sha), "wb").write(b"changed")
    out = prereg(env, make_plan(env, mode="REAL", fee_text="regular tier schedule capture\n",
                                fee_over={"fixture": False}))
    assert "NOT_ELIGIBLE" in codes(out)
    assert any("full verify" in p["detail"] for p in out["problems"])


def test_only_one_real_plan_may_be_preregistered(env, monkeypatch):
    # check_plan is bypassed here so the rule can be tested without any real inputs; the plans stay fixtures
    def ok(plan, folder, led, ok_full, now):
        data = open(os.path.join(folder, plan["fee_evidence"]["path"]), "rb").read()
        return [], {plan["fee_evidence"]["sha256"]: data}
    monkeypatch.setattr(CC, "check_plan", ok)
    a = prereg(env, make_plan(env, "a", mode="REAL"))
    assert a["status"] == "PREREGISTERED" and a["mode"] == "REAL"
    b = prereg(env, make_plan(env, "b", mode="REAL", over=lambda p: p.update(prepared_by="someone else")))
    assert b["status"] == "REJECTED" and codes(b) == ["CHANGED_IMMUTABLE_INPUT"]


def test_a_real_record_would_match_the_intake_format(env, tmp_path):
    sha, out = computed(env)
    rep = json.load(open(os.path.join(env["cal"], "runs", sha, "report.json")))
    plan = json.load(open(os.path.join(out["calibration_folder"], CC.PLAN_NAME)))
    reg = json.load(open(os.path.join(env["cal"], "plans", sha, "registration.json")))
    folder = str(tmp_path / "schema_only")
    os.makedirs(folder)
    ev = {}
    for name in ("calibration_table.csv", CC.PLAN_NAME, "fee_schedule.txt"):
        data = open(os.path.join(out["calibration_folder"], name), "rb").read()
        open(os.path.join(folder, name), "wb").write(data)
        ev[name] = hashlib.sha256(data).hexdigest()
    rec = CC._record(dict(plan, mode="REAL"), reg, rep["pairs"], {k: ev[k] for k in ("calibration_table.csv",
                                                                                   CC.PLAN_NAME)})
    assert {c["status"] for c in rec["components"].values()} == {"CALIBRATED"}
    problems, _ = MI._check_calibration(rec, folder, NOW)   # schema check only; nothing is pinned
    assert [p for p in problems if p["code"] != "UNLISTED_FILE"] == []


@pytest.mark.parametrize("over,code", [
    (lambda p: p["budgets"].update(max_symbols=1), "BUDGET_EXCEEDED"),
    (lambda p: p["budgets"].update(max_total_bars=100), "BUDGET_EXCEEDED"),
    (lambda p: p["parameters"].update(lookback_bars=200), "INSUFFICIENT_HISTORY"),
])
def test_budgets_and_history_are_enforced(env, over, code):
    pr = prereg(env, make_plan(env, over=over))
    out = CC.run(pr["plan_sha256"], env["intake"], env["cal"], now=NOW)
    assert out["status"] == "REJECTED" and code in codes(out)
    assert not os.path.exists(os.path.join(env["cal"], "runs"))


def test_changed_method_source_refuses_the_run(env, monkeypatch):
    pr = prereg(env, make_plan(env))
    real = CC.method_source_hashes()
    monkeypatch.setattr(CC, "method_source_hashes", lambda: dict(real, **{"core/cost_calibration.py": "0" * 64}))
    with pytest.raises(MI.Refusal) as e:
        CC.run(pr["plan_sha256"], env["intake"], env["cal"], now=NOW)
    assert e.value.code == "METHOD_SOURCE_CHANGED"


def test_tampering_with_pinned_state_is_refused(env):
    sha, _ = computed(env)
    p = os.path.join(env["cal"], "plans", sha, "plan", CC.PLAN_NAME)
    open(p, "ab").write(b" ")
    with pytest.raises(MI.Refusal) as e:
        CC.run(sha, env["intake"], env["cal"], now=NOW)
    assert e.value.code == "STATE_INTEGRITY"
    assert CC.readiness(env["intake"], env["cal"], now=NOW)["exit_code"] == 15


@pytest.mark.parametrize("rel", ["state/shadow/x", "state/market_intake_is_fine_but/../research_engine/x", "core/x"])
def test_the_state_folder_may_not_be_inside_protected_locations(rel):
    with pytest.raises(MI.Refusal):
        CC.CalibrationState(os.path.normpath(os.path.join(APP, *rel.split("/"))))


# ======================================================================== readiness and command line
def test_readiness_is_not_ready_with_fixture_runs_only(env):
    computed(env)
    r = CC.readiness(env["intake"], env["cal"], now=NOW)
    assert r["status"] == "NOT_READY" and r["exit_code"] == 2 and r["fixture_runs_eligible"] is False
    ok = {c["id"]: c["ok"] for c in r["checks"]}
    assert ok == {"intake_state_verified": True, "real_exploration_data_imported": False,
                  "real_plan_preregistered": False, "method_sources_unchanged": False,
                  "real_calibration_computed": False, "calibration_pinned_in_intake": False}
    assert len(r["fixture_runs"]) == 1 and len(r["next"]) == 4
    assert r["next"][0].startswith("python -m core.market_intake") and "import --bundle" in r["next"][0]
    md = CC.render_markdown(r)
    assert md.startswith("# Cost calibration readiness: NOT_READY") and "[ ] real_plan_preregistered" in md


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "core.cost_calibration", *args], cwd=APP, capture_output=True,
                          text=True, timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def test_the_command_line_runs_the_fixture_flow_with_exit_codes(env):
    plan = make_plan(env)
    p = _cli("--state-dir", env["cal"], "preregister", "--plan", plan, "--intake-state", env["intake"])
    j = json.loads(p.stdout)
    assert p.returncode == 0 and j["status"] == "PREREGISTERED"
    p = _cli("--state-dir", env["cal"], "run", "--plan", j["plan_sha256"], "--intake-state", env["intake"])
    assert p.returncode == 0 and json.loads(p.stdout)["status"] == "COMPUTED"
    p = _cli("--state-dir", env["cal"], "run", "--plan", j["plan_sha256"], "--intake-state", env["intake"])
    assert p.returncode == 0 and json.loads(p.stdout)["status"] == "ALREADY_COMPUTED"
    p = _cli("--state-dir", env["cal"], "readiness", "--intake-state", env["intake"])
    assert p.returncode == 2 and json.loads(p.stdout)["status"] == "NOT_READY"
    p = _cli("--state-dir", env["cal"], "readiness", "--intake-state", env["intake"], "--format", "md")
    assert p.returncode == 2 and p.stdout.startswith("# Cost calibration readiness")
    p = _cli("--state-dir", env["cal"], "fetch")
    assert p.returncode == 15
    p = _cli("--state-dir", os.path.join(APP, "state", "shadow", "x"), "readiness")
    assert p.returncode == 15 and json.loads(p.stdout)["problems"][0]["code"] == "STATE_UNSAFE"


# ======================================================================== isolation
def test_the_module_has_no_network_trading_scheduler_or_llm_imports():
    t = ast.parse(open(os.path.join(APP, "core", "cost_calibration.py"), encoding="utf-8").read())
    names = [a.name for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names] + \
        [n.module or "" for n in ast.walk(t) if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if n.split(".")[0] in ("socket", "requests", "urllib", "urllib3", "http", "ssl",
                                                       "ccxt", "websocket", "websockets", "subprocess", "asyncio",
                                                       "sched", "threading", "anthropic", "openai")]
    assert {n for n in names if n.startswith("core")} <= {"core", "core.research_engine",
                                                          "core.research_engine.jobs"}
    assert [n for n in names if n == "core"] and "market_intake" in open(
        os.path.join(APP, "core", "cost_calibration.py"), encoding="utf-8").read(), "the intake is the data path"


def test_nothing_outside_the_tests_imports_the_calibration():
    hits = []
    for d, dirs, files in os.walk(APP):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            path = os.path.join(d, fn)
            if fn.endswith(".py") and path != os.path.join(APP, "core", "cost_calibration.py"):
                src = open(path, encoding="utf-8", errors="replace").read()
                if re.search(r"\bcore\.cost_calibration\b|from core import[^\n]*\bcost_calibration\b|"
                             r"^\s*import cost_calibration\b", src, re.M):
                    hits.append(os.path.relpath(path, APP).replace(os.sep, "/"))
    # approved (PAPER-WIRE): the paper-test input contract reads the pinned calibration through this module
    # approved (P3 DEV-ESTIMATE): the offline DEV estimate reads the pinned calibration run through this module
    assert hits in ([], ["core/paper_contract.py"], ["core/dev_estimate.py", "core/paper_contract.py"])


def test_rl1_and_confirmatory_gates_are_unchanged():
    assert RD.CONFIRMATORY_START is None and RD.ENABLED_ROLES == ("SYNTHETIC",)


def test_live_trading_is_still_locked():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
