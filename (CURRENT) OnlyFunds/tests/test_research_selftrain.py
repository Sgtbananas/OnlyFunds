"""Single-command offline self-training acceptance: ``python -m core.research_training --state-dir DIR self-train``.
Fresh run, repeat, resume, and fail-closed behaviour (rejection, integrity failure, pause, halt, lock, non-isolated
state). Every child process, including the validator that self-train starts, loads the network guard via a
``sitecustomize`` on PYTHONPATH."""
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone

import pytest

from core import research_training as T
from core import research_validation as V
from core.research_engine import jobs as J
from core.research_engine import orchestrator as O

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BARS = 2000
BATCH = f"rl4a.planted.s7.n{BARS}"
SITE = textwrap.dedent("""
    try:
        import of2_net_guard  # records and blocks external network, as in the parent test run
    except ImportError:
        import socket
        def _blocked(*a, **k):
            raise OSError("network blocked in self-train test process")
        socket.socket.connect = _blocked
        socket.getaddrinfo = _blocked
""")


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    """Every Python process started from here (the self-train CLI and the validator it starts) loads the guard."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(SITE)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(site)] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    return tmp_path


def cli(*args, timeout=600):
    p = subprocess.run([sys.executable, "-m", "core.research_training", *args], cwd=APP, capture_output=True,
                       text=True, timeout=timeout, env=dict(os.environ))
    try:
        out = json.loads(p.stdout)
    except ValueError:
        out = None
    return p.returncode, out, p


def selftrain(root, *extra):
    return cli("--state-dir", str(root), "self-train", "--bars", str(BARS), *extra)


def _tree(path, skip=()):
    out = {}
    for d, _, files in os.walk(str(path)):
        for fn in files:
            rel = os.path.relpath(os.path.join(d, fn), str(path))
            if fn.endswith(".lock") or rel.split(os.sep)[0] in skip:
                continue
            out[rel] = hashlib.sha256(open(os.path.join(d, fn), "rb").read()).hexdigest()
    return out


def _events(root):
    return [json.loads(l) for l in open(os.path.join(str(root), "candidates", "register.jsonl"), encoding="utf-8")]


def test_child_processes_load_the_network_guard(guarded):
    p = subprocess.run([sys.executable, "-c", "import socket, sys; print(socket.getaddrinfo.__name__)"], cwd=APP,
                       capture_output=True, text=True, timeout=60, env=dict(os.environ))
    assert p.stdout.strip() in ("_guarded_gai", "_blocked"), p.stderr


# ============================================================================ fresh run and repeat
def test_a_fresh_single_command_run_trains_validates_and_reports(guarded):
    root = guarded / "re"
    code, out, p = selftrain(root)
    assert code == 0, p.stdout + p.stderr
    assert out["status"] in ("SELF_TRAIN_VERIFIED_WORKING_TREE", "SELF_TRAIN_VERIFIED_COMMITTED")
    assert out["cycle_status"] == "COMPLETED" and out["validation_written"] is True and out["research_only"]
    assert out["labels"]["SYN-000001"] == "SYNTHETIC_SIGNAL_DETECTED"
    assert sorted(out["labels"].values()).count("NO_SYNTHETIC_SIGNAL") == 4
    assert "refused" in out["promotion"]
    rec = json.load(open(out["validation_record"]))
    assert rec["status"] == out["validation_status"] and rec["eligible_for_promotion"] is False
    assert sum(e["type"] == "TRIAL_REGISTERED" for e in _events(root)) == 5


def test_repeating_the_command_creates_no_trials_and_rewrites_nothing(guarded):
    root = guarded / "re"
    assert selftrain(root)[0] == 0
    before = _tree(root, skip=("reports",))  # RL0 writes one new cycle report per cycle by design
    reports_before = set(os.listdir(root / "reports"))
    code, out, _ = selftrain(root)
    assert code == 0 and out["validation_written"] is False
    after = _tree(root, skip=("reports",))
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    assert changed <= {"jobs.jsonl", "state.json"}  # only RL0's CYCLE_STARTED / CYCLE_ENDED records
    events = [json.loads(l) for l in open(root / "jobs.jsonl", encoding="utf-8")]
    assert {e["type"] for e in events[len(events) - 2:]} == {"CYCLE_STARTED", "CYCLE_ENDED"}
    assert set(os.listdir(root / "reports")) > reports_before
    assert sum(e["type"] == "TRIAL_REGISTERED" for e in _events(root)) == 5
    assert all(j["attempts"] == 1 for j in J.JobStore(str(root)).verify()["jobs"].values())


def test_a_run_interrupted_mid_training_resumes_without_duplicate_trials(guarded):
    root = guarded / "re"
    crash = subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
        import os, sys
        sys.path.insert(0, {APP!r})
        from core import research_training as T
        n = [0]
        real = T.train_and_evaluate
        def second_trial_dies(*a, **k):
            n[0] += 1
            if n[0] == 2:
                os._exit(7)
            return real(*a, **k)
        T.train_and_evaluate = second_trial_dies
        sys.exit(T.main(["--state-dir", {str(root)!r}, "self-train", "--bars", "{BARS}"]))
    """)], cwd=APP, capture_output=True, text=True, timeout=600, env=dict(os.environ))
    assert crash.returncode == 7, crash.stderr
    code, out, p = selftrain(root)
    assert code == 0, p.stdout + p.stderr
    ev = _events(root)
    assert [sum(e["type"] == t for e in ev) for t in ("TRIAL_REGISTERED", "TRIAL_STARTED", "TRIAL_RESULT")] == [5, 5, 5]
    assert out["labels"]["SYN-000001"] == "SYNTHETIC_SIGNAL_DETECTED"


def test_a_run_stopped_before_validation_is_completed_by_the_next_command(guarded):
    root = guarded / "re"
    assert cli("--state-dir", str(root), "run-cycle", "--bars", str(BARS))[0] == 0  # trained, not validated
    assert not (root / "validation").exists()
    code, out, _ = selftrain(root)
    assert code == 0 and out["validation_written"] is True


# ============================================================================ fail closed
def test_pause_refuses_before_anything_is_written(guarded):
    root = guarded / "re"
    O.pause(str(root), "test")
    before = _tree(root)
    code, out, _ = selftrain(root)
    assert code == O.EXIT_PAUSED == 12 and out["status"] == "REFUSED_PAUSED" and _tree(root) == before
    O.resume(str(root))
    assert selftrain(root)[0] == 0


def test_halt_refuses_before_anything_is_written(guarded):
    root = guarded / "re"
    O.write_halt(str(root), ["test"], datetime.now(timezone.utc))
    before = _tree(root)
    code, out, _ = selftrain(root)
    assert code == O.EXIT_HALTED == 13 and out["status"] == "REFUSED_HALTED" and _tree(root) == before


def test_an_integrity_failure_during_the_run_fails_closed(guarded):
    root = guarded / "re"
    crash = subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
        import os, sys
        sys.path.insert(0, {APP!r})
        from core import research_training as T
        from core.research_engine import candidates as C
        C.CandidateRegister.record_result = lambda *a, **k: os._exit(9)   # outcome written, result not recorded
        T.main(["--state-dir", {str(root)!r}, "self-train", "--bars", "{BARS}"])
    """)], cwd=APP, capture_output=True, text=True, timeout=600, env=dict(os.environ))
    assert crash.returncode == 9, crash.stderr
    f = root / "training" / BATCH / "SYN-000001.outcome.json"
    os.chmod(f, 0o666)
    f.write_bytes(f.read_bytes().replace(b'"direction":1', b'"direction":-1'))
    code, out, _ = selftrain(root)
    assert code == O.EXIT_HALTED and out["status"] == "FAILED_CYCLE" and "HALTED_INTEGRITY" in out["reason"]
    assert not (root / "validation").exists()
    assert selftrain(root)[0] == O.EXIT_HALTED  # stays refused until the halt is acknowledged


def test_rejected_trials_fail_closed_without_validation(guarded):
    root = guarded / "re"
    code, out, _ = cli("--state-dir", str(root), "self-train", "--bars", "600")
    assert code == T.EXIT_NOT_VERIFIED == 2 and out["status"] == "FAILED_EVALUATION"
    assert "INCOMPLETE_REJECTED_TRIALS" in out["reason"] and not (root / "validation").exists()


def test_a_validator_rejection_fails_closed_and_keeps_earlier_records(guarded):
    root = guarded / "re"
    code, first, _ = selftrain(root)
    assert code == 0
    p = root / "training" / BATCH / "evaluation.json"
    os.chmod(p, 0o666)
    ev = json.loads(p.read_text(encoding="utf-8"))
    ev["trials"]["SYN-000002"]["label"] = "SYNTHETIC_SIGNAL_DETECTED"
    p.write_text(json.dumps(ev), encoding="utf-8")
    code, out, _ = selftrain(root)
    assert code == 2 and out["status"] == "FAILED_VALIDATION" and out["validation_status"] == "REJECTED"
    assert os.path.exists(first["validation_record"])  # the earlier verified record is preserved


def test_a_held_runner_lock_fails_closed(guarded):
    root = guarded / "re"
    os.makedirs(root)
    lock = J.instance_lock(str(root / O.LOCK_FILE))
    assert lock.acquire()
    try:
        code, out, _ = selftrain(root)
    finally:
        lock.release()
    assert code == O.EXIT_LOCKED and out["status"] == "FAILED_CYCLE"


def test_an_explicit_isolated_state_folder_is_required(guarded, monkeypatch):
    monkeypatch.setenv("OF2_STATE_DIR", str(guarded / "default_state"))
    code, out, _ = cli("self-train", "--bars", str(BARS))
    assert code == O.EXIT_REFUSED and "explicit --state-dir" in out["reason"]
    assert not (guarded / "default_state").exists()
    inside = os.path.join(APP, "state", "research_engine_selftrain_refusal_probe")
    code, out, _ = cli("--state-dir", inside, "self-train", "--bars", str(BARS))
    assert code == O.EXIT_REFUSED and "outside the app's state" in out["reason"]
    assert not os.path.exists(inside)


# ============================================================================ independence, protocol, live lock
def test_the_validator_runs_in_a_separate_process(guarded):
    root = guarded / "re"
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
        import json, sys
        sys.path.insert(0, {APP!r})
        from core import research_training as T
        out = T.self_train({str(root)!r}, bars={BARS})
        print(json.dumps({{"status": out["status"], "validator_loaded": "core.research_validation" in sys.modules}}))
    """)], cwd=APP, capture_output=True, text=True, timeout=600, env=dict(os.environ))
    res = json.loads(p.stdout)
    assert res["status"].startswith("SELF_TRAIN_VERIFIED") and res["validator_loaded"] is False


def test_the_protocol_is_unchanged():
    assert T.CONFIG == V.PROTOCOL
    assert T.config_hash(T.CONFIG) == V.sha(V.canonical(V.PROTOCOL).encode())
    assert T.fixed_specs("synthetic.x")[0]["params"] == {"lookback": 1} and len(T.fixed_specs("synthetic.x")) == 5


def test_live_trading_is_still_locked():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
