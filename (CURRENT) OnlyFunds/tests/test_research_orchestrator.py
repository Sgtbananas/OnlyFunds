"""RL0 research orchestrator: job store, lock and lease, restart recovery, duplicates, budgets, pause, integrity
halt, CLI, report stub and import isolation. Everything runs in temporary folders; subprocesses load the network
guard (or block the network themselves) before anything else."""
import ast
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone

import pytest

from core.research_engine import budgets as B
from core.research_engine import cli
from core.research_engine import jobs as J
from core.research_engine import orchestrator as O
from core.research_engine import report as R

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PKG = os.path.join(APP, "core", "research_engine")
T0 = datetime(2026, 11, 7, 0, 0, tzinfo=timezone.utc)

PRELUDE = textwrap.dedent(f"""
    import os, sys
    sys.path.insert(0, {APP!r})
    try:
        import of2_net_guard  # records and blocks external network, as in the parent test run
    except ImportError:
        import socket
        def _blocked(*a, **k):
            raise OSError("network blocked in research-engine test subprocess")
        socket.socket.connect = _blocked
        socket.getaddrinfo = _blocked
""")


class Clock:
    def __init__(self, start=T0):
        self.t = start
        self.m = 0.0

    def now(self):
        return self.t

    def mono(self):
        return self.m

    def advance(self, seconds):
        self.t += timedelta(seconds=seconds)
        self.m += seconds


def _orch(root, clock=None, handlers=None, **kw):
    clock = clock or Clock()
    return O.Orchestrator(str(root), handlers=handlers, now_fn=clock.now, mono_fn=clock.mono, **kw)


def _events(root):
    path = os.path.join(str(root), J.JOBS_FILE)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _types(root, t):
    return [e for e in _events(root) if e["type"] == t]


def _tree(path):
    """Hashes of every file under ``path`` except OS lock files (their content is irrelevant and Windows refuses
    reads of a locked byte range)."""
    out = {}
    for d, _, files in os.walk(str(path)):
        for fn in files:
            if fn.endswith(".lock"):
                continue
            p = os.path.join(d, fn)
            with open(p, "rb") as f:
                out[os.path.relpath(p, str(path))] = hashlib.sha256(f.read()).hexdigest()
    return out


def _run_py(code, timeout=120, env=None):
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    e.update(env or {})
    return subprocess.run([sys.executable, "-c", PRELUDE + textwrap.dedent(code)], cwd=APP, capture_output=True,
                          text=True, timeout=timeout, env=e)


def _cli(root, *args, env=None, timeout=120):
    code = f"from core.research_engine import cli\nraise SystemExit(cli.main({['--state-dir', str(root), *args]!r}))"
    p = _run_py(code, timeout=timeout, env=env)
    try:
        out = json.loads(p.stdout)
    except ValueError:
        out = None
    return p.returncode, out, p


def _write_budgets(root, **values):
    os.makedirs(str(root), exist_ok=True)
    with open(os.path.join(str(root), B.BUDGETS_FILE), "w", encoding="utf-8") as f:
        json.dump(values, f)


# ============================================================================ basic cycle, ids, duplicates
def test_noop_cycle_runs_planned_jobs_and_writes_report(tmp_path):
    root = tmp_path / "re"
    res = _orch(root).run_cycle(O.noop_plan("k", 3))
    assert res["status"] == "COMPLETED" and res["exit_code"] == 0
    c = res["cycle"]
    assert (c["submitted_new"], c["claimed"], c["succeeded"]) == (3, 3, 3)
    v = J.JobStore(str(root)).verify()
    assert v["ok"], v
    assert {j["state"] for j in v["jobs"].values()} == {"SUCCEEDED"}
    assert len(os.listdir(root / "outputs")) == 3
    rep = json.load(open(res["report"], encoding="utf-8"))
    assert rep["job_states"] == {"SUCCEEDED": 3}
    assert os.path.exists(res["report"][:-5] + ".md")
    assert json.load(open(root / "reports" / "LATEST.json"))["cycle_id"] == c["cycle_id"]
    assert [e["type"] for e in _events(root)][0] == "CYCLE_STARTED"
    assert [e["type"] for e in _events(root)][-1] == "CYCLE_ENDED"


def test_job_id_depends_only_on_kind_params_and_key():
    a = J.job_id_for("NOOP", {"i": 1, "x": [1, 2]}, "k")
    assert a == J.job_id_for("NOOP", {"x": [1, 2], "i": 1}, "k")  # key order irrelevant
    assert len({a, J.job_id_for("NOOP", {"i": 2, "x": [1, 2]}, "k"), J.job_id_for("NOOP", {"i": 1, "x": [1, 2]}, "k2"),
                J.job_id_for("OTHER", {"i": 1, "x": [1, 2]}, "k")}) == 4


def test_submit_is_idempotent(tmp_path):
    st = J.JobStore(str(tmp_path / "re"))
    j1, created1 = st.submit("NOOP", {"i": 1}, "k", T0)
    j2, created2 = st.submit("NOOP", {"i": 1}, "k", T0 + timedelta(hours=1))
    assert created1 and not created2 and j1["id"] == j2["id"]
    assert len(_types(tmp_path / "re", "SUBMITTED")) == 1


def test_rerunning_the_same_cycle_key_creates_and_runs_nothing_new(tmp_path):
    root = tmp_path / "re"
    _orch(root).run_cycle(O.noop_plan("2026-11-07", 3))
    outputs = _tree(root / "outputs")
    res = _orch(root).run_cycle(O.noop_plan("2026-11-07", 3))
    assert (res["cycle"]["submitted_new"], res["cycle"]["claimed"]) == (0, 0)
    assert len(_types(root, "SUBMITTED")) == 3 and len(_types(root, "SUCCEEDED")) == 3
    assert _tree(root / "outputs") == outputs
    res = _orch(root).run_cycle(O.noop_plan("2026-11-08", 3))
    assert (res["cycle"]["submitted_new"], res["cycle"]["succeeded"]) == (3, 3)


def test_a_succeeded_job_is_never_claimed_again(tmp_path):
    st = J.JobStore(str(tmp_path / "re"))
    st.submit("NOOP", {}, "k", T0)
    j = st.claim_next("a", T0, 60)
    st.complete(j["id"], j["lease"]["token"], T0, "0" * 64)
    assert st.claim_next("a", T0, 60) is None


def test_unknown_job_kind_in_plan_is_refused_before_anything_is_written(tmp_path):
    root = tmp_path / "re"
    with pytest.raises(ValueError):
        _orch(root).run_cycle([{"kind": "TRADE", "params": {}, "key": "k"}])
    assert not root.exists()


# ============================================================================ leases
def test_lease_expiry_marks_the_job_interrupted_and_it_is_retried(tmp_path):
    st = J.JobStore(str(tmp_path / "re"))
    st.submit("NOOP", {}, "k", T0)
    j = st.claim_next("a", T0, 60)
    assert st.recover(T0 + timedelta(seconds=59), runner_gone=False) == []
    rec = st.recover(T0 + timedelta(seconds=60), runner_gone=False)
    assert rec == [{"job_id": j["id"], "reason": "lease expired", "retry": True}]
    again = st.claim_next("b", T0 + timedelta(seconds=61), 60)
    assert again["id"] == j["id"] and again["attempts"] == 2 and again["interruptions"] == 1


def test_heartbeat_extends_the_lease(tmp_path):
    st = J.JobStore(str(tmp_path / "re"))
    st.submit("NOOP", {}, "k", T0)
    j = st.claim_next("a", T0, 60)
    st.heartbeat(j["id"], j["lease"]["token"], T0 + timedelta(seconds=50), 60)
    assert st.recover(T0 + timedelta(seconds=100), runner_gone=False) == []
    st.complete(j["id"], j["lease"]["token"], T0 + timedelta(seconds=105), "0" * 64)
    assert st.get(j["id"])["state"] == "SUCCEEDED"


def test_completion_after_lease_expiry_is_refused(tmp_path):
    st = J.JobStore(str(tmp_path / "re"))
    st.submit("NOOP", {}, "k", T0)
    j = st.claim_next("a", T0, 60)
    with pytest.raises(J.LeaseLost):
        st.complete(j["id"], j["lease"]["token"], T0 + timedelta(seconds=60), "0" * 64)
    with pytest.raises(J.LeaseLost):
        st.heartbeat(j["id"], j["lease"]["token"], T0 + timedelta(seconds=61), 60)
    assert st.get(j["id"])["state"] == "RUNNING"


def test_a_replaced_token_cannot_complete_heartbeat_or_fail(tmp_path):
    st = J.JobStore(str(tmp_path / "re"))
    st.submit("NOOP", {}, "k", T0)
    old = st.claim_next("a", T0, 60)
    st.recover(T0 + timedelta(seconds=61), runner_gone=False)
    new = st.claim_next("b", T0 + timedelta(seconds=62), 60)
    t = T0 + timedelta(seconds=63)
    for call in (lambda: st.complete(old["id"], old["lease"]["token"], t, "0" * 64),
                 lambda: st.heartbeat(old["id"], old["lease"]["token"], t, 60),
                 lambda: st.fail(old["id"], old["lease"]["token"], t, "x"),
                 lambda: st.release(old["id"], old["lease"]["token"], t, "x")):
        with pytest.raises(J.LeaseLost):
            call()
    assert st.interrupt(old["id"], t, "stale", token=old["lease"]["token"]) is False
    st.complete(new["id"], new["lease"]["token"], t, "0" * 64)
    assert len(_types(tmp_path / "re", "SUCCEEDED")) == 1


def test_a_job_whose_lease_expires_while_running_is_not_completed_and_is_retried(tmp_path):
    clock = Clock()
    calls = []

    def slow(ctx):
        calls.append(1)
        if len(calls) == 1:
            clock.advance(400)  # longer than the 300 s lease, without a heartbeat
        return {"n": len(calls)}

    root = tmp_path / "re"
    res = _orch(root, clock, handlers={"SLOW": slow}).run_cycle([{"kind": "SLOW", "params": {}, "key": "k"}])
    assert res["cycle"]["lease_lost"] == 1 and res["cycle"]["succeeded"] == 0  # not retried in the same cycle
    job = list(J.JobStore(str(root)).verify()["jobs"].values())[0]
    assert job["state"] == "PENDING" and job["interruptions"] == 1
    # the output written by the expired attempt is reused, not recomputed
    res = _orch(root, clock, handlers={"SLOW": slow}).run_cycle([])
    assert res["cycle"]["succeeded"] == 1 and res["cycle"]["resumed"] == 1 and len(calls) == 1


def test_heartbeating_handler_keeps_its_lease(tmp_path):
    clock = Clock()

    def long_job(ctx):
        for _ in range(5):
            clock.advance(200)
            ctx.heartbeat()
        return {}

    res = _orch(tmp_path / "re", clock, handlers={"LONG": long_job}).run_cycle(
        [{"kind": "LONG", "params": {}, "key": "k"}])
    assert res["cycle"]["succeeded"] == 1 and res["cycle"]["lease_lost"] == 0
    assert len(_types(tmp_path / "re", "HEARTBEAT")) == 5


# ============================================================================ restart and recovery
def crashing_runner(root, jobs):
    return f"""
        from core.research_engine import orchestrator as O
        def crash(ctx):
            os._exit(7)  # the process dies mid-job: no cleanup, no event, the job stays RUNNING
        O.Orchestrator({str(root)!r}, handlers={{"NOOP": crash}}).run_cycle(O.noop_plan("k", {jobs}))
    """


def test_restart_after_a_crash_mid_job_recovers_and_retries_without_duplicates(tmp_path):
    root = tmp_path / "re"
    p = _run_py(crashing_runner(root, 2))
    assert p.returncode == 7, p.stderr
    st = J.JobStore(str(root))
    jobs = st.verify()["jobs"]
    assert sorted(j["state"] for j in jobs.values()) == ["PENDING", "RUNNING"]
    assert not (root / "outputs").exists()
    # restart immediately (the dead runner's lease has not expired): the free runner lock proves it is gone
    res = _orch(root, Clock(datetime.now(timezone.utc))).run_cycle(O.noop_plan("k", 2))
    c = res["cycle"]
    assert len(c["recovered"]) == 1 and c["recovered"][0]["reason"].startswith("runner no longer running")
    assert (c["submitted_new"], c["succeeded"]) == (0, 2)
    v = st.verify()
    assert v["ok"] and {j["state"] for j in v["jobs"].values()} == {"SUCCEEDED"}
    crashed = [j for j in v["jobs"].values() if j["interruptions"] == 1]
    assert len(crashed) == 1 and crashed[0]["attempts"] == 2
    assert len(_types(root, "SUBMITTED")) == 2 and len(_types(root, "SUCCEEDED")) == 2
    assert len(os.listdir(root / "outputs")) == 2


def test_a_crash_after_the_output_is_written_resumes_without_rerunning_the_job(tmp_path):
    root = tmp_path / "re"
    p = _run_py(f"""
        from core.research_engine import jobs as J, orchestrator as O
        J.JobStore.complete = lambda *a, **k: os._exit(8)  # dies between writing the output and recording success
        O.Orchestrator({str(root)!r}).run_cycle(O.noop_plan("k", 1))
    """)
    assert p.returncode == 8, p.stderr
    out = os.listdir(root / "outputs")
    assert len(out) == 1
    before = _tree(root / "outputs")
    calls = []
    res = _orch(root, handlers={"NOOP": lambda ctx: calls.append(1) or {}}).run_cycle(O.noop_plan("k", 1))
    assert calls == [] and res["cycle"]["resumed"] == 1 and res["cycle"]["succeeded"] == 1
    assert _tree(root / "outputs") == before
    assert J.JobStore(str(root)).verify()["ok"]


def test_a_crash_between_log_append_and_snapshot_is_recovered_not_halted(tmp_path):
    root = tmp_path / "re"
    st = J.JobStore(str(root))
    st.submit("NOOP", {"i": 0}, "a", T0)
    stale = open(root / "state.json", "rb").read()
    st.submit("NOOP", {"i": 1}, "b", T0)
    with open(root / "state.json", "wb") as f:
        f.write(stale)  # as if the process died after appending the second event
    v = st.verify()
    assert v["ok"] and any("behind the log" in n for n in v["notes"])
    res = _orch(root).run_cycle([])
    assert res["status"] == "COMPLETED" and res["cycle"]["succeeded"] == 2
    assert J.JobStore(str(root)).verify()["notes"] == []


def test_retries_stop_after_max_attempts(tmp_path):
    root = tmp_path / "re"
    boom = {"BOOM": lambda ctx: (_ for _ in ()).throw(RuntimeError("job error"))}
    plan = [{"kind": "BOOM", "params": {}, "key": "k"}]
    r1 = _orch(root, handlers=boom).run_cycle(plan)
    r2 = _orch(root, handlers=boom).run_cycle(plan)
    r3 = _orch(root, handlers=boom).run_cycle(plan)
    assert [r["cycle"]["failed_retry"] for r in (r1, r2, r3)] == [1, 1, 0]
    assert r3["cycle"]["failed_final"] == 1
    job = list(J.JobStore(str(root)).verify()["jobs"].values())[0]
    assert job["state"] == "FAILED_FINAL" and job["attempts"] == 3 and "job error" in job["last_error"]
    r4 = _orch(root, handlers=boom).run_cycle(plan)
    assert r4["cycle"]["claimed"] == 0  # never claimed again
    assert r1["exit_code"] == r4["exit_code"] == 0  # a job error is not an engine failure


def test_a_failed_job_succeeds_on_retry(tmp_path):
    root = tmp_path / "re"
    n = []

    def flaky(ctx):
        n.append(1)
        if len(n) == 1:
            raise ValueError("transient")
        return {"ok": True}

    plan = [{"kind": "FLAKY", "params": {}, "key": "k"}]
    assert _orch(root, handlers={"FLAKY": flaky}).run_cycle(plan)["cycle"]["failed_retry"] == 1
    assert _orch(root, handlers={"FLAKY": flaky}).run_cycle(plan)["cycle"]["succeeded"] == 1
    assert len(n) == 2


def test_a_crash_on_the_last_attempt_ends_failed_final(tmp_path):
    root = tmp_path / "re"
    for _ in range(3):
        assert _run_py(crashing_runner(root, 1)).returncode == 7
    res = _orch(root).run_cycle(O.noop_plan("k", 1))
    job = list(J.JobStore(str(root)).verify()["jobs"].values())[0]
    assert job["state"] == "FAILED_FINAL" and job["attempts"] == 3 and job["interruptions"] == 3
    assert res["cycle"]["recovered"][0]["retry"] is False and res["cycle"]["claimed"] == 0


# ============================================================================ single runner, concurrent claims
def test_a_second_runner_is_refused_while_the_lock_is_held(tmp_path):
    root = tmp_path / "re"
    _orch(root).run_cycle(O.noop_plan("k", 1))
    lock = J.instance_lock(str(root / O.LOCK_FILE))
    assert lock.acquire()
    try:
        before = _tree(root)
        res = _orch(root).run_cycle(O.noop_plan("k2", 2))
        assert res["status"] == "REFUSED_LOCKED" and res["exit_code"] == O.EXIT_LOCKED == 9
        assert _tree(root) == before
    finally:
        lock.release()
    assert _orch(root).run_cycle(O.noop_plan("k2", 2))["cycle"]["succeeded"] == 2


SLOW_RUNNER = """
    import json, time
    from core.research_engine import orchestrator as O
    def slow(ctx):
        time.sleep(0.15)
        return {{"i": ctx.params["index"]}}
    r = O.Orchestrator({root!r}, handlers={{"NOOP": slow}}).run_cycle(O.noop_plan("k", 6))
    print(json.dumps({{"status": r["status"], "succeeded": (r.get("cycle") or {{}}).get("succeeded", 0)}}))
"""


def test_concurrent_runners_in_separate_processes_never_duplicate_work(tmp_path):
    root = tmp_path / "re"
    os.makedirs(root)
    code = PRELUDE + textwrap.dedent(SLOW_RUNNER.format(root=str(root)))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    procs = [subprocess.Popen([sys.executable, "-c", code], cwd=APP, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, env=env) for _ in range(4)]
    results = []
    for p in procs:
        out, err = p.communicate(timeout=180)
        assert p.returncode == 0, err
        results.append(json.loads(out))
    assert {r["status"] for r in results} <= {"COMPLETED", "REFUSED_LOCKED"}
    assert sum(r["succeeded"] for r in results) == 6
    assert len(_types(root, "SUBMITTED")) == 6 and len(_types(root, "CLAIMED")) == 6
    assert len(_types(root, "SUCCEEDED")) == 6 and len(os.listdir(root / "outputs")) == 6
    assert J.JobStore(str(root)).verify()["ok"]


def test_concurrent_claims_without_the_runner_lock_are_still_atomic(tmp_path):
    """Even if processes bypass the single-runner lock, the store lock gives each job to exactly one claimer."""
    root = tmp_path / "re"
    st = J.JobStore(str(root))
    for i in range(40):
        st.submit("NOOP", {"i": i}, "k", T0)
    code = PRELUDE + textwrap.dedent(f"""
        import json
        from datetime import datetime, timezone
        from core.research_engine import jobs as J
        st, got = J.JobStore({str(root)!r}), []
        while True:
            j = st.claim_next("p%d" % os.getpid(), datetime.now(timezone.utc), 600)
            if j is None:
                break
            got.append(j["id"])
        print(json.dumps(got))
    """)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    procs = [subprocess.Popen([sys.executable, "-c", code], cwd=APP, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, env=env) for _ in range(4)]
    claimed = []
    for p in procs:
        out, err = p.communicate(timeout=180)
        assert p.returncode == 0, err
        claimed.append(json.loads(out))
    flat = [c for got in claimed for c in got]
    assert len(flat) == 40 and len(set(flat)) == 40
    assert len(_types(root, "CLAIMED")) == 40
    v = st.verify()
    assert v["ok"] and {j["state"] for j in v["jobs"].values()} == {"RUNNING"}


def test_store_lock_timeout_raises_store_busy(tmp_path):
    root = tmp_path / "re"
    st = J.JobStore(str(root), lock_timeout=0.2)
    st.submit("NOOP", {}, "k", T0)
    lock = J.instance_lock(st.lock_path)
    assert lock.acquire()
    try:
        with pytest.raises(J.StoreBusy):
            st.submit("NOOP", {}, "k2", T0)
    finally:
        lock.release()


# ============================================================================ pause
def test_pause_makes_the_next_cycle_do_nothing(tmp_path):
    root = tmp_path / "re"
    _orch(root).run_cycle(O.noop_plan("k", 1))
    assert O.pause(str(root), "testing")["ok"]
    before = _tree(root)
    res = _orch(root).run_cycle(O.noop_plan("k2", 3))
    assert res["status"] == "REFUSED_PAUSED" and res["exit_code"] == O.EXIT_PAUSED
    assert _tree(root) == before
    assert O.resume(str(root))["ok"]
    assert _orch(root).run_cycle(O.noop_plan("k2", 3))["cycle"]["succeeded"] == 3


def test_pause_during_a_cycle_stops_further_claims(tmp_path):
    root = tmp_path / "re"

    def pausing(ctx):
        if ctx.params["index"] == 0:
            O.pause(str(root), "operator")
        return {}

    res = _orch(root, handlers={"NOOP": pausing}).run_cycle(O.noop_plan("k", 4))
    assert res["status"] == "STOPPED_PAUSED" and res["cycle"]["succeeded"] == 1
    states = sorted(j["state"] for j in J.JobStore(str(root)).verify()["jobs"].values())
    assert states == ["PENDING", "PENDING", "PENDING", "SUCCEEDED"]
    O.resume(str(root))
    assert _orch(root).run_cycle(O.noop_plan("k", 4))["cycle"]["succeeded"] == 3


@pytest.mark.parametrize("content", [b"", b"not json", b"[1,2]", None])
def test_an_unreadable_pause_flag_still_pauses(tmp_path, content):
    root = tmp_path / "re"
    os.makedirs(root)
    if content is None:
        os.makedirs(root / O.PAUSE_FILE)
    else:
        (root / O.PAUSE_FILE).write_bytes(content)
    assert O.pause_state(str(root)) is not None
    assert _orch(root).run_cycle(O.noop_plan("k", 1))["status"] == "REFUSED_PAUSED"
    assert not (root / J.JOBS_FILE).exists()


# ============================================================================ integrity halt
def _rewrite_line(root, index, fn):
    path = root / J.JOBS_FILE
    lines = path.read_bytes().decode("utf-8").splitlines(keepends=True)
    lines[index] = fn(lines[index])
    path.write_bytes("".join(lines).encode("utf-8"))


def _tamper_edit(root):
    _rewrite_line(root, 1, lambda l: l.replace('"index":0', '"index":9'))


def _tamper_delete_middle(root):
    _rewrite_line(root, 2, lambda l: "")


def _tamper_truncate_last(root):
    p = root / J.JOBS_FILE
    p.write_bytes(p.read_bytes()[:-20])


def _tamper_delete_last_line(root):
    p = root / J.JOBS_FILE
    lines = p.read_bytes().splitlines(keepends=True)
    p.write_bytes(b"".join(lines[:-1]))


def _tamper_garbage(root):
    with open(root / J.JOBS_FILE, "ab") as f:
        f.write(b"{garbage\n")


def _tamper_output(root):
    out = root / "outputs" / sorted(os.listdir(root / "outputs"))[0]
    os.chmod(out, 0o666)
    out.write_bytes(out.read_bytes().replace(b'"noop":true', b'"noop":false'))


def _tamper_delete_output(root):
    os.remove(root / "outputs" / sorted(os.listdir(root / "outputs"))[0])


def _tamper_snapshot(root):
    snap = json.loads((root / "state.json").read_text(encoding="utf-8"))
    next(iter(snap["jobs"].values()))["state"] = "PENDING"
    (root / "state.json").write_text(json.dumps(snap), encoding="utf-8")


def _tamper_snapshot_garbage(root):
    (root / "state.json").write_text("{", encoding="utf-8")


TAMPERS = [_tamper_edit, _tamper_delete_middle, _tamper_truncate_last, _tamper_delete_last_line, _tamper_garbage,
           _tamper_output, _tamper_delete_output, _tamper_snapshot, _tamper_snapshot_garbage]


@pytest.mark.parametrize("tamper", TAMPERS, ids=[t.__name__[8:] for t in TAMPERS])
def test_an_integrity_failure_halts_and_later_cycles_refuse(tmp_path, tamper):
    root = tmp_path / "re"
    _orch(root).run_cycle(O.noop_plan("k", 2))
    tamper(root)
    calls = []
    res = _orch(root, handlers={"NOOP": lambda ctx: calls.append(1) or {}}).run_cycle(O.noop_plan("k2", 2))
    assert res["status"] == "HALTED_INTEGRITY" and res["exit_code"] == O.EXIT_HALTED
    assert res["problems"] and calls == []
    halt = O.halt_state(str(root))
    assert halt and halt["problems"] == res["problems"]
    before = _tree(root)
    again = _orch(root).run_cycle(O.noop_plan("k3", 2))
    assert again["status"] == "REFUSED_HALTED" and again["exit_code"] == O.EXIT_HALTED
    assert _tree(root) == before


def test_an_invalid_existing_output_halts_instead_of_being_trusted(tmp_path):
    root = tmp_path / "re"
    st = J.JobStore(str(root))
    job, _ = st.submit("NOOP", {"index": 0}, "k:0", T0)
    os.makedirs(st.outputs_dir)
    with open(st.output_path(job["id"]), "w") as f:
        json.dump({"job_id": job["id"], "kind": "NOOP", "payload": {"x": 1}, "payload_sha256": "0" * 64}, f)
    res = _orch(root).run_cycle(O.noop_plan("k", 1))
    assert res["status"] == "HALTED_INTEGRITY" and "not a valid output" in res["problems"][0]


def test_a_store_change_from_outside_during_a_cycle_halts(tmp_path):
    root = tmp_path / "re"

    def tamper_mid_cycle(ctx):
        if ctx.params["index"] == 0:
            _rewrite_line(root, 2, lambda l: l.replace('"index":1', '"index":7'))
        return {}

    res = _orch(root, handlers={"NOOP": tamper_mid_cycle}).run_cycle(O.noop_plan("k", 3))
    assert res["status"] == "HALTED_INTEGRITY"
    assert O.halt_state(str(root)) is not None


@pytest.mark.parametrize("content", [b"", b"garbage", b"[]", None])
def test_an_unreadable_halt_flag_still_halts(tmp_path, content):
    root = tmp_path / "re"
    os.makedirs(root)
    if content is None:
        os.makedirs(root / O.HALT_FILE)
    else:
        (root / O.HALT_FILE).write_bytes(content)
    res = _orch(root).run_cycle(O.noop_plan("k", 1))
    assert res["status"] == "REFUSED_HALTED" and not (root / J.JOBS_FILE).exists()


def test_acknowledging_a_halt_needs_the_phrase_and_a_passing_check(tmp_path):
    root = tmp_path / "re"
    _orch(root).run_cycle(O.noop_plan("k", 2))
    good = (root / J.JOBS_FILE).read_bytes()
    _tamper_edit(root)
    assert _orch(root).run_cycle([])["status"] == "HALTED_INTEGRITY"
    assert not O.acknowledge_halt(str(root), "acknowledge integrity halt")["ok"]  # wrong phrase
    still = O.acknowledge_halt(str(root), O.ACK_PHRASE)
    assert not still["ok"] and still["problems"]  # not repaired yet
    assert O.halt_state(str(root)) is not None
    (root / J.JOBS_FILE).write_bytes(good)  # the user repairs the record
    ok = O.acknowledge_halt(str(root), O.ACK_PHRASE)
    assert ok["ok"] and O.halt_state(str(root)) is None
    assert _types(root, "HALT_ACKNOWLEDGED")
    assert not O.acknowledge_halt(str(root), O.ACK_PHRASE)["ok"]  # nothing to acknowledge now
    assert _orch(root).run_cycle(O.noop_plan("k2", 1))["status"] == "COMPLETED"
    control = [json.loads(l)["event"] for l in (root / O.CONTROL_LOG).read_text().splitlines()]
    assert control == ["HALTED_INTEGRITY", "HALT_ACKNOWLEDGED"]


def test_pause_and_resume_do_not_release_a_halt(tmp_path):
    root = tmp_path / "re"
    _orch(root).run_cycle(O.noop_plan("k", 1))
    _tamper_edit(root)
    _orch(root).run_cycle([])
    O.pause(str(root))
    O.resume(str(root))
    assert _orch(root).run_cycle([])["status"] == "REFUSED_HALTED"


# ============================================================================ budgets
def test_job_budget_limits_claims_per_cycle(tmp_path):
    root = tmp_path / "re"
    _write_budgets(root, max_jobs_per_cycle=2)
    r1 = _orch(root).run_cycle(O.noop_plan("k", 5))
    assert r1["status"] == "STOPPED_BUDGET" and r1["cycle"]["claimed"] == 2 and "job budget" in r1["cycle"]["stop_reason"]
    r2 = _orch(root).run_cycle(O.noop_plan("k", 5))
    r3 = _orch(root).run_cycle(O.noop_plan("k", 5))
    assert [r["cycle"]["succeeded"] for r in (r2, r3)] == [2, 1] and r3["status"] == "COMPLETED"


def test_wall_time_budget_stops_claiming(tmp_path):
    root = tmp_path / "re"
    _write_budgets(root, max_wall_seconds=10)
    clock = Clock()

    def six_seconds(ctx):
        clock.advance(6)
        return {}

    res = _orch(root, clock, handlers={"NOOP": six_seconds}).run_cycle(O.noop_plan("k", 5))
    assert res["status"] == "STOPPED_BUDGET" and res["cycle"]["succeeded"] == 2
    assert "wall-time budget" in res["cycle"]["stop_reason"]


def test_storage_budget_refuses_before_claiming(tmp_path):
    root = tmp_path / "re"
    _orch(root).run_cycle(O.noop_plan("k", 1))
    _write_budgets(root, max_disk_bytes=100)
    res = _orch(root).run_cycle(O.noop_plan("k2", 2))
    assert res["status"] == "STOPPED_BUDGET" and res["cycle"]["claimed"] == 0
    assert "storage budget" in res["cycle"]["stop_reason"]


def test_storage_budget_blocks_an_output_and_releases_the_job_without_using_an_attempt(tmp_path):
    root = tmp_path / "re"
    _orch(root).run_cycle(O.noop_plan("k", 1))
    size = B.dir_size(str(root))
    big = {"BIG": lambda ctx: {"blob": "x" * 50000}}
    _write_budgets(root, max_disk_bytes=size + 20000)
    res = _orch(root, handlers=big).run_cycle([{"kind": "BIG", "params": {}, "key": "b"}])
    assert res["status"] == "STOPPED_BUDGET" and res["cycle"]["succeeded"] == 0
    job = [j for j in J.JobStore(str(root)).verify()["jobs"].values() if j["kind"] == "BIG"][0]
    assert job["state"] == "PENDING" and job["attempts"] == 0
    assert not os.path.exists(J.JobStore(str(root)).output_path(job["id"]))
    assert len(_types(root, "RELEASED")) == 1


@pytest.mark.parametrize("bad", [
    {"max_jobs_per_cycle": 21}, {"max_wall_seconds": 7201}, {"max_workers": 5},
    {"max_disk_bytes": 2 * 1024 ** 3 + 1}, {"max_jobs_per_cycle": 0}, {"max_workers": True},
    {"max_workers": 2.0}, {"unknown": 1}, "not json", [1],
])
def test_budgets_may_only_lower_the_defaults_and_bad_files_refuse_the_cycle(tmp_path, bad):
    root = tmp_path / "re"
    os.makedirs(root)
    (root / B.BUDGETS_FILE).write_text(bad if isinstance(bad, str) else json.dumps(bad), encoding="utf-8")
    with pytest.raises(B.BudgetConfigError):
        B.load_budgets(str(root))
    before = _tree(root)
    res = _orch(root).run_cycle(O.noop_plan("k", 1))
    assert res["status"] == "REFUSED_CONFIG" and res["exit_code"] == O.EXIT_CONFIG
    assert _tree(root) == before


def test_budget_defaults_are_the_provisional_d26_values():
    b = B.load_budgets(os.path.join(os.sep, "nonexistent_research_root"))
    assert (b.max_jobs_per_cycle, b.max_wall_seconds, b.max_workers, b.max_disk_bytes) == (20, 7200, 4, 2 * 1024 ** 3)
    assert b.source == "defaults" and "provisional" in b.status and "D-26" in b.status


@pytest.mark.parametrize("cpus,workers,expected", [(16, 4, "4"), (4, 4, "3"), (1, 4, "1"), (16, 1, "1")])
def test_worker_env_caps_pools_below_the_cpu_count(cpus, workers, expected):
    b = B.Budgets(max_jobs_per_cycle=1, max_wall_seconds=1, max_workers=workers, max_disk_bytes=1, source="t")
    assert B.worker_env(b, cpu_count=cpus) == {"LOKY_MAX_CPU_COUNT": expected}


# ============================================================================ CLI
def test_cli_end_to_end_in_a_separate_process(tmp_path):
    root = tmp_path / "re"
    code, out, p = _cli(root, "status")
    assert code == 0 and out["initialised"] is False and not root.exists(), p.stderr
    code, out, p = _cli(root, "run-cycle", "--cycle-key", "d1", "--noop-jobs", "4")
    assert code == 0 and out["status"] == "COMPLETED" and out["cycle"]["succeeded"] == 4, p.stderr
    code, out, _ = _cli(root, "run-cycle", "--cycle-key", "d1", "--noop-jobs", "4")
    assert code == 0 and out["cycle"]["submitted_new"] == 0 and out["cycle"]["claimed"] == 0
    assert _cli(root, "pause", "--reason", "test")[0] == 0
    code, out, _ = _cli(root, "run-cycle", "--cycle-key", "d2")
    assert code == O.EXIT_PAUSED and out["status"] == "REFUSED_PAUSED"
    assert _cli(root, "resume")[0] == 0
    code, out, _ = _cli(root, "status")
    assert out["job_counts"] == {"SUCCEEDED": 4} and out["integrity"]["ok"] and out["paused"] is None
    assert out["latest_report"]["status"] == "COMPLETED"
    assert _cli(root, "verify")[0] == 0
    _tamper_edit(root)
    assert _cli(root, "verify")[0] == O.EXIT_HALTED
    code, out, _ = _cli(root, "run-cycle", "--cycle-key", "d3")
    assert code == O.EXIT_HALTED and out["status"] == "HALTED_INTEGRITY"
    assert _cli(root, "ack-halt", "--phrase", "wrong")[0] == O.EXIT_REFUSED
    assert _cli(root, "run-cycle", "--cycle-key", "d4", "--noop-jobs", "0")[0] == O.EXIT_REFUSED


def test_cli_removes_exchange_credentials_before_running(tmp_path, monkeypatch):
    monkeypatch.setenv("COINEX_ACCESS_ID", "dummy-not-a-secret")
    monkeypatch.setenv("BINANCE_API_KEY", "dummy-not-a-secret")
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", os.environ.get("LOKY_MAX_CPU_COUNT", "15"))  # restored afterwards
    seen = {}
    real = O.Orchestrator.run_cycle

    def spy(self, plan):
        seen["env"] = {k for k in os.environ if k.startswith(("COINEX_", "BINANCE_API"))}
        return real(self, plan)

    monkeypatch.setattr(O.Orchestrator, "run_cycle", spy)
    assert cli.main(["--state-dir", str(tmp_path / "re"), "run-cycle", "--noop-jobs", "1"]) == 0
    assert seen["env"] == set()
    assert "COINEX_ACCESS_ID" not in os.environ and "BINANCE_API_KEY" not in os.environ
    assert os.environ["LOKY_MAX_CPU_COUNT"] == B.worker_env(B.load_budgets(str(tmp_path / "re")))["LOKY_MAX_CPU_COUNT"]


def test_status_and_verify_are_read_only(tmp_path):
    root = tmp_path / "re"
    _orch(root).run_cycle(O.noop_plan("k", 2))
    before = _tree(root)
    st = O.status(str(root))
    assert st["job_counts"] == {"SUCCEEDED": 2} and st["budgets"]["source"] == "defaults"
    J.JobStore(str(root)).verify()
    _cli(root, "status")
    _cli(root, "verify")
    assert _tree(root) == before


def test_default_root_honours_the_state_dir_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("OF2_STATE_DIR", str(tmp_path / "st"))
    assert O.default_root() == os.path.join(str(tmp_path / "st"), "research_engine")
    monkeypatch.delenv("OF2_STATE_DIR")
    assert O.default_root() == os.path.join(APP, "state", "research_engine")
    assert not (tmp_path / "st").exists()


def test_the_engine_writes_only_inside_its_root(tmp_path):
    root = tmp_path / "work" / "re"
    sibling = tmp_path / "work" / "other.txt"
    os.makedirs(root.parent)
    sibling.write_text("x")
    before = _tree(tmp_path)
    _orch(root).run_cycle(O.noop_plan("k", 3))
    O.pause(str(root))
    O.resume(str(root))
    after = _tree(tmp_path)
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    assert changed and all(k.startswith(os.path.join("work", "re") + os.sep) for k in changed)


# ============================================================================ report
def test_the_report_states_its_scope_and_makes_no_research_claim(tmp_path):
    root = tmp_path / "re"
    res = _orch(root).run_cycle(O.noop_plan("k", 1))
    md = open(res["report"][:-5] + ".md", encoding="utf-8").read().lower()
    rep = json.load(open(res["report"], encoding="utf-8"))
    assert rep["scope"] == R.SCOPE_STATEMENT and "no-op" in md and "provisional" in md
    for word in ("profit", "edge found", "recommend", "promoted to", "validated strategy"):
        assert word not in md
    with pytest.raises(J.OutputExists):  # reports are write-once
        R.write(str(root), rep)


# ============================================================================ isolation
FORBIDDEN_MODULES = ("core.paper_trader", "core.trade_execution", "core.safety_halt", "core.safety_limits",
                     "core.risk_manager", "core.coinex_client", "core.live_data", "core.forward", "core.session",
                     "core.strategy_approval", "core.selection", "core.data_manager", "core.core_data",
                     "requests", "urllib3", "ccxt", "http.client", "urllib.request", "websocket", "websockets",
                     "main", "run_paper", "streamlit")


def test_importing_the_engine_loads_no_trading_safety_or_network_module():
    p = _run_py("""
        import json
        before = set(sys.modules)
        from core.research_engine import cli, orchestrator, jobs, budgets, report
        print(json.dumps(sorted(set(sys.modules) - before)))
    """)
    assert p.returncode == 0, p.stderr
    loaded = set(json.loads(p.stdout))
    bad = sorted(m for m in loaded if m in FORBIDDEN_MODULES or m.startswith(("core.capital", "core.safety")))
    assert bad == []
    assert not any(m.startswith(("pandas", "numpy", "sklearn")) for m in loaded)


def test_engine_source_has_no_forbidden_or_network_imports():
    names = []
    for fn in sorted(os.listdir(PKG)):
        if not fn.endswith(".py"):
            continue
        tree = ast.parse(open(os.path.join(PKG, fn), encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names.append(node.module or "")
    allowed_core = {"core.research_engine", "core.research_engine.budgets", "core.research_engine.jobs",
                    "core.research_engine.report", "core.research_engine.orchestrator"}
    assert {n for n in names if n.startswith("core")} <= allowed_core
    for n in names:
        assert n.split(".")[0] not in ("socket", "requests", "urllib", "urllib3", "http", "ssl", "ccxt",
                                       "websocket", "websockets", "subprocess", "asyncio"), n


def test_engine_root_is_not_inside_protected_state():
    root = O.default_root()
    for protected in ("shadow", "shadow_experimental", "forward_deployments"):
        assert os.path.join("state", protected) not in root
    assert os.path.basename(root) == "research_engine"
