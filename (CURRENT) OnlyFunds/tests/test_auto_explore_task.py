"""Nightly wrapper of the exploration research (research/auto_explore_task.py). Offline; the research module is
replaced by a small stub child, so no market data (real or fixture) is read here."""
import ast
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location("auto_explore_task_under_test",
                                               os.path.join(ROOT, "research", "auto_explore_task.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

TUESDAY = datetime(2026, 11, 10, 1, 0, 5, tzinfo=timezone.utc)
MONDAY = datetime(2026, 11, 16, 1, 0, 5, tzinfo=timezone.utc)

STUB = r'''
import json, os, sys
a = sys.argv[1:]
state = a[a.index("--state-dir") + 1]
mode = os.environ.get("STUB_MODE", "ok")
with open(os.path.join(state, "stub_calls.jsonl"), "a") as f:
    f.write(json.dumps({"argv": a, "leaked": sorted(k for k in os.environ if k.startswith(("BINANCE_API", "API_KEY")))}) + "\n")
if "verify" in a:
    ok = mode != "verify_bad"
    print(json.dumps({"ok": ok, "problems": [] if ok else ["EXP-000002: recomputed result differs"], "recomputed": 3, "trials": 3}))
    sys.exit(0 if ok else 2)
if mode == "locked":
    print(json.dumps({"status": "REFUSED", "reason": "another run holds the lock"})); sys.exit(15)
if mode == "crash":
    sys.stderr.write("Traceback: boom\n"); sys.exit(1)
if mode == "refused":
    print(json.dumps({"status": "REFUSED", "reason": "panel.json differs from the pinned copy"})); sys.exit(15)
n = int(a[a.index("--random-trials") + 1])
print(json.dumps({"status": "CYCLE_COMPLETE", "trials_total": 3 + n, "registered_this_cycle": n,
                  "survivors": ["EXP-000002"] if mode == "survivor" else [], "passed_dev_gate": []}))
'''


@pytest.fixture
def setup(tmp_path):
    stub = tmp_path / "stub.py"
    stub.write_text(STUB, encoding="utf-8")
    state = tmp_path / "state"
    state.mkdir()

    def go(mode="ok", now=TUESDAY, trials=0, extra_env=None, extra_args=None):
        if trials:
            with open(state / "register.jsonl", "w", encoding="utf-8") as f:
                for i in range(trials):
                    f.write(json.dumps({"kind": "trial", "trial_id": f"EXP-{i + 1:06d}"}) + "\n")
                f.write(json.dumps({"kind": "result", "trial_id": "EXP-000001"}) + "\n")
        env = dict(os.environ, STUB_MODE=mode, **(extra_env or {}))
        code = T.run(["--state-dir", str(state), "--device", "cpu"] + (extra_args or []), now=now,
                     child_command=[sys.executable, "-B", str(stub)], environ=env)
        journal = [json.loads(x) for x in open(state / "task" / "task_journal.jsonl", encoding="utf-8")]
        health = state / "task" / "HEALTH_LATEST.json"
        calls = [json.loads(x) for x in open(state / "stub_calls.jsonl", encoding="utf-8")]
        return code, journal, json.load(open(health, encoding="utf-8")) if health.exists() else None, calls
    return go


def test_a_normal_night_runs_one_cycle_keyed_by_the_utc_date(setup):
    code, journal, health, calls = setup()
    assert code == T.EXIT_OK and len(journal) == 1 and health["level"] == "OK" and health["problems"] == []
    argv = calls[0]["argv"]
    assert argv[argv.index("run-cycle"):] == ["run-cycle", "--cycle-key", "2026-11-10", "--random-trials", "25"]
    assert len(calls) == 1 and journal[0]["trials_total"] == 28 and journal[0]["registered"] == 25


def test_the_search_stops_adding_trials_when_the_budget_is_spent(setup):
    assert [T.trials_to_request(n) for n in (0, 974, 975, 990, 1000, 1200)] == [25, 25, 25, 10, 0, 0]
    code, journal, health, calls = setup(trials=T.TOTAL_TRIAL_BUDGET - 10)
    assert calls[0]["argv"][-1] == "10" and journal[0]["trials_before"] == 990 and not journal[0]["budget_spent"]
    code, journal, health, calls = setup(trials=T.TOTAL_TRIAL_BUDGET)
    assert calls[-1]["argv"][-1] == "0" and journal[-1]["budget_spent"] and code == T.EXIT_OK


def test_a_universe_run_passes_its_universe_and_uses_its_own_budget(setup, tmp_path):
    uni = tmp_path / "UNIVERSE.json"
    uni.write_text("{}", encoding="utf-8")
    code, journal, health, calls = setup(trials=490, extra_args=["--universe-file", str(uni), "--budget", "500"])
    argv = calls[-1]["argv"]
    assert argv[argv.index("--universe-file") + 1] == str(uni) and argv[-1] == "10"
    assert journal[-1]["budget"] == 500 and journal[-1]["universe_file"] == str(uni)
    for bad in (["--budget", "5000"], ["--budget", "0"], ["--nightly-trials", "99"]):
        with pytest.raises(SystemExit):
            T.run(bad, child_command=["unused"], environ={})


def test_verify_runs_on_mondays_only_and_a_failed_verify_is_a_failure(setup):
    _, _, _, calls = setup(now=TUESDAY)
    assert not any("verify" in c["argv"] for c in calls)
    code, journal, health, calls = setup(now=MONDAY)
    assert code == T.EXIT_OK and "verify" in calls[-1]["argv"] and journal[-1]["verify_ok"] is True
    code, journal, health, _ = setup(mode="verify_bad", now=MONDAY)
    assert code == T.EXIT_FAILED and health["level"] == "FAILED" and "weekly verify failed" in health["problems"][0]


def test_a_survivor_is_flagged_for_review_and_nothing_else_happens(setup):
    code, journal, health, calls = setup(mode="survivor")
    assert code == T.EXIT_SURVIVOR and health["level"] == "SURVIVOR" and health["survivors"] == ["EXP-000002"]
    assert "for a person to review" in health["meaning"] and "Not evidence of profit" in health["meaning"]
    assert len(calls) == 1                                       # one child: the cycle; nothing is promoted or started


@pytest.mark.parametrize("mode,reason", [("crash", "cycle failed (exit 1)"), ("refused", "panel.json differs")])
def test_a_failed_or_refused_cycle_is_recorded_as_failed_with_its_log(setup, mode, reason):
    code, journal, health, _ = setup(mode=mode)
    assert code == T.EXIT_FAILED and health["level"] == "FAILED" and reason in health["problems"][0]
    assert journal[-1]["cycle_exit"] in (1, 15)


def test_a_second_instance_is_refused_and_leaves_the_health_file_alone(setup):
    setup()
    code, journal, health, _ = setup(mode="locked")
    assert code == T.EXIT_LOCKED and journal[-1]["level"] == "LOCKED" and health["level"] == "OK"


def test_credentials_in_the_environment_never_reach_the_child(setup):
    code, journal, _, calls = setup(extra_env={"BINANCE_API_KEY": "x", "API_KEY_TEST": "y"})
    assert calls[0]["leaked"] == [] and journal[0]["credential_variables_removed"] == 2
    assert "BINANCE_API_KEY" not in json.dumps(journal)          # only the count is recorded, never a name or value


def test_the_wrapper_imports_only_the_standard_library_and_never_the_research_module():
    src = open(os.path.join(ROOT, "research", "auto_explore_task.py"), encoding="utf-8").read()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    assert mods == {"argparse", "json", "os", "subprocess", "sys", "time", "datetime"}
    for word in ("requests", "socket", "urllib", "Register-ScheduledTask", "schtasks", "trade_execution"):
        assert word not in src, word


def test_the_registration_script_matches_the_shadow_tasks_settings():
    ps = open(os.path.join(ROOT, "research", "register_explore_task.ps1"), encoding="utf-8").read()
    for need in ("auto_explore_task.py", "T01:00:00Z", "MultipleInstances IgnoreNew", "-RunLevel Limited",
                 "-LogonType Interactive", "StartWhenAvailable", "Unregister-ScheduledTask",
                 "research_auto_top50", "UNIVERSE.json", "--universe-file", "--budget 500", "Test-Path"):
        assert need in ps, need
    assert "Highest" not in ps and "-Password" not in ps and "SYSTEM" not in ps
