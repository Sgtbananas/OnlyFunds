"""Research cycle orchestrator (RL0: runs no-op jobs only).

A cycle:
1. Refuses, writing nothing, if the integrity halt flag (``HALTED_INTEGRITY``) or the pause flag (``PAUSE``) is
   present. Both are fail-closed: a flag that exists but cannot be read still counts.
2. Takes the single-runner lock (``engine.lock``, the shadow task's OS instance lock). A second runner exits
   with code 9 (``EXIT_LOCKED``, as the shadow task does) and changes nothing.
3. Loads the budgets (an invalid ``budgets.json`` refuses the cycle) and verifies the store (hash chain, snapshot,
   recorded output hashes). Any integrity problem writes ``HALTED_INTEGRITY`` and stops. Later cycles refuse
   until you acknowledge the halt with the exact phrase, and only once the check passes again.
4. Records ``CYCLE_STARTED``. Holding the runner lock proves no other runner is alive, so every job still RUNNING
   belongs to a runner that died: it is marked INTERRUPTED and retried (up to its attempt limit).
5. Submits the cycle plan idempotently (a job already known is not created again).
6. Claims and runs jobs one at a time, re-checking halt, pause and budgets before every claim:
   - an existing output from an interrupted attempt is verified and reused (``resumed``), not recomputed;
   - an output that fails verification halts the engine;
   - a job that raises is recorded FAILED and retried on a later cycle until its attempts are used up;
   - a job whose lease is lost (expired, or replaced) is not completed; it is marked INTERRUPTED and retried;
   - a job is attempted at most once per cycle, so a job that always fails cannot loop within a cycle.
7. Verifies the store again, records ``CYCLE_ENDED`` and writes the cycle report.

Nothing here schedules itself, connects to a network, reads credentials or touches trading state.
"""
from __future__ import annotations

import copy
import json
import os
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from core.research_engine import report as report_mod
from core.research_engine.budgets import (BudgetConfigError, BudgetExceeded, BudgetTracker, load_budgets)
from core.research_engine.jobs import (APP_ROOT, DEFAULT_MAX_ATTEMPTS, IntegrityError, JobStore, LeaseLost,
                                       OutputExists, atomic_write_json, canonical, instance_lock, iso,
                                       sha256_bytes, sha256_file, shadow_task, utcnow, write_once_bytes)

ENGINE_DIR = "research_engine"
LOCK_FILE = "engine.lock"
PAUSE_FILE = "PAUSE"
HALT_FILE = "HALTED_INTEGRITY"
CONTROL_LOG = "control_events.jsonl"
ACK_PHRASE = "ACKNOWLEDGE INTEGRITY HALT"
DEFAULT_LEASE_SECONDS = 300
NOOP = "NOOP"

EXIT_OK = 0
EXIT_LOCKED = shadow_task().EXIT_LOCKED  # 9
EXIT_CRASHED = shadow_task().EXIT_CRASHED  # 10
EXIT_PAUSED = 12
EXIT_HALTED = 13
EXIT_CONFIG = 14
EXIT_REFUSED = 15


def default_root() -> str:
    return os.path.join(os.environ.get("OF2_STATE_DIR") or os.path.join(APP_ROOT, "state"), ENGINE_DIR)


def noop_handler(ctx: "JobContext") -> Dict[str, Any]:
    """Does nothing. Its output depends only on the job, so a retry produces the same bytes."""
    return {"noop": True, "kind": ctx.job["kind"], "params": ctx.job["params"]}


DEFAULT_HANDLERS: Dict[str, Callable[["JobContext"], Dict[str, Any]]] = {NOOP: noop_handler}


def noop_plan(cycle_key: str, count: int) -> List[Dict[str, Any]]:
    return [{"kind": NOOP, "params": {"index": i}, "key": f"{cycle_key}:{i}"} for i in range(count)]


# ------------------------------------------------------------------------------------- flags (fail-closed)
def _flag(root: str, name: str, what: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(root, name)
    if not os.path.lexists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {"reason": f"{name} is present but unreadable; treated as {what}"}
    if not isinstance(data, dict):
        return {"reason": f"{name} is present but not a valid record; treated as {what}"}
    return data


def pause_state(root: str) -> Optional[Dict[str, Any]]:
    return _flag(root, PAUSE_FILE, "paused")


def halt_state(root: str) -> Optional[Dict[str, Any]]:
    return _flag(root, HALT_FILE, "halted")


def control_event(root: str, event: str, now, **data) -> None:
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, CONTROL_LOG), "a", encoding="utf-8", newline="\n") as f:
        f.write(canonical({"time": iso(now), "event": event, **data}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def pause(root: str, reason: str = "", now=None) -> Dict[str, Any]:
    now = now or utcnow()
    if pause_state(root) is not None:
        return {"ok": True, "message": "already paused", "pause": pause_state(root)}
    os.makedirs(root, exist_ok=True)
    rec = {"paused_at": iso(now), "reason": str(reason)[:500]}
    atomic_write_json(os.path.join(root, PAUSE_FILE), rec)
    control_event(root, "PAUSED", now, reason=rec["reason"])
    return {"ok": True, "message": "paused: no job will be claimed until resumed", "pause": rec}


def resume(root: str, now=None) -> Dict[str, Any]:
    now = now or utcnow()
    path = os.path.join(root, PAUSE_FILE)
    if not os.path.lexists(path):
        return {"ok": True, "message": "not paused"}
    try:
        os.remove(path)
    except OSError as e:
        return {"ok": False, "message": f"could not remove {PAUSE_FILE} ({e.__class__.__name__}); still paused"}
    control_event(root, "RESUMED", now)
    return {"ok": True, "message": "resumed (an integrity halt, if any, still applies)"}


def write_halt(root: str, problems: List[str], now, cycle_id: Optional[str] = None) -> Dict[str, Any]:
    os.makedirs(root, exist_ok=True)
    rec = {"halted_at": iso(now), "cycle_id": cycle_id, "problems": list(problems)[:50],
           "release": f"fix the cause, then run: ack-halt --phrase \"{ACK_PHRASE}\""}
    atomic_write_json(os.path.join(root, HALT_FILE), rec)
    control_event(root, "HALTED_INTEGRITY", now, cycle_id=cycle_id, problems=rec["problems"])
    return rec


def acknowledge_halt(root: str, phrase: str, now=None) -> Dict[str, Any]:
    """Release the integrity halt: the exact phrase AND a passing integrity check are both required."""
    now = now or utcnow()
    if phrase != ACK_PHRASE:
        return {"ok": False, "message": f"refused: type the exact phrase \"{ACK_PHRASE}\""}
    if halt_state(root) is None:
        return {"ok": False, "message": "refused: no integrity halt is active"}
    v = JobStore(root).verify()
    if not v["ok"]:
        return {"ok": False, "message": "refused: the integrity check still fails; the halt stays",
                "problems": v["problems"]}
    try:
        JobStore(root).append_meta("HALT_ACKNOWLEDGED", now, halt=halt_state(root))
        os.remove(os.path.join(root, HALT_FILE))
    except (OSError, IntegrityError) as e:
        return {"ok": False, "message": f"refused: could not release the halt ({e.__class__.__name__})"}
    if os.path.lexists(os.path.join(root, HALT_FILE)):
        return {"ok": False, "message": "refused: the halt file is still present"}
    control_event(root, "HALT_ACKNOWLEDGED", now)
    return {"ok": True, "message": "integrity halt acknowledged; the next cycle may run"}


# ------------------------------------------------------------------------------------- jobs
class JobContext:
    def __init__(self, orch: "Orchestrator", job: Dict[str, Any]):
        self._orch = orch
        self.job = copy.deepcopy(job)

    @property
    def params(self) -> Dict[str, Any]:
        return self.job["params"]

    def now(self):
        return self._orch.now()

    def heartbeat(self) -> str:
        """Extend the lease. Raises LeaseLost if it has already expired or been replaced."""
        return self._orch.store.heartbeat(self.job["id"], self.job["lease"]["token"], self._orch.now(),
                                          self._orch.lease_seconds)


def validate_plan(plan, handlers) -> List[Dict[str, Any]]:
    out = []
    for item in plan:
        if not isinstance(item, dict) or set(item) != {"kind", "params", "key"}:
            raise ValueError("each plan item must have exactly: kind, params, key")
        if item["kind"] not in handlers:
            raise ValueError(f"no handler for job kind {item['kind']!r}")
        out.append(item)
    return out


class Orchestrator:
    def __init__(self, root: Optional[str] = None, handlers=None, now_fn=None, mono_fn=None,
                 lease_seconds: float = DEFAULT_LEASE_SECONDS, max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                 owner: Optional[str] = None):
        self.root = os.path.abspath(root or default_root())
        self.handlers = dict(DEFAULT_HANDLERS if handlers is None else handlers)
        self.now = now_fn or utcnow
        self.mono = mono_fn or time.monotonic
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self.owner = owner or f"pid{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.store = JobStore(self.root)

    def _result(self, status, code, message, **extra) -> Dict[str, Any]:
        return {"status": status, "exit_code": code, "message": message, **extra}

    def run_cycle(self, plan) -> Dict[str, Any]:
        plan = validate_plan(plan, self.handlers)
        if halt_state(self.root) is not None:
            return self._result("REFUSED_HALTED", EXIT_HALTED, "integrity halt active; nothing done",
                                halt=halt_state(self.root))
        if pause_state(self.root) is not None:
            return self._result("REFUSED_PAUSED", EXIT_PAUSED, "paused; nothing done", pause=pause_state(self.root))
        os.makedirs(self.root, exist_ok=True)
        lock = instance_lock(os.path.join(self.root, LOCK_FILE))
        if not lock.acquire():
            return self._result("REFUSED_LOCKED", EXIT_LOCKED, "another research runner holds the lock; nothing done")
        try:
            return self._locked_cycle(plan)
        finally:
            lock.release()

    def _locked_cycle(self, plan) -> Dict[str, Any]:
        if halt_state(self.root) is not None:
            return self._result("REFUSED_HALTED", EXIT_HALTED, "integrity halt active; nothing done")
        if pause_state(self.root) is not None:
            return self._result("REFUSED_PAUSED", EXIT_PAUSED, "paused; nothing done")
        try:
            budgets = load_budgets(self.root)
        except BudgetConfigError as e:
            return self._result("REFUSED_CONFIG", EXIT_CONFIG, f"budgets refused: {e}; nothing done")
        cycle_id = utcnow().strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid.uuid4().hex[:6]
        v = self.store.verify()
        if not v["ok"]:
            write_halt(self.root, v["problems"], self.now(), cycle_id)
            return self._result("HALTED_INTEGRITY", EXIT_HALTED, "integrity check failed before the cycle",
                                problems=v["problems"], cycle_id=cycle_id)
        s: Dict[str, Any] = {"cycle_id": cycle_id, "owner": self.owner, "status": "COMPLETED",
                             "started_at": iso(self.now()), "ended_at": None, "submitted_new": 0, "claimed": 0,
                             "succeeded": 0, "resumed": 0, "failed_retry": 0, "failed_final": 0, "lease_lost": 0,
                             "recovered": [], "stop_reason": None, "problems": []}
        tracker = BudgetTracker(budgets, self.root, self.mono)
        try:
            self.store.append_meta("CYCLE_STARTED", self.now(), cycle_id=cycle_id, owner=self.owner,
                                   plan_size=len(plan), budgets=budgets.as_dict())
            s["recovered"] = self.store.recover(self.now(), runner_gone=True)
            for item in plan:
                _, created = self.store.submit(item["kind"], item["params"], item["key"], self.now(),
                                               self.max_attempts)
                s["submitted_new"] += int(created)
            self._run_jobs(s, tracker)
            post = self.store.verify()
            if not post["ok"]:
                raise IntegrityError(post["problems"])
        except IntegrityError as e:
            s.update(status="HALTED_INTEGRITY", problems=e.problems, ended_at=iso(self.now()))
            write_halt(self.root, e.problems, self.now(), cycle_id)
            return self._result("HALTED_INTEGRITY", EXIT_HALTED, "integrity failure; engine halted",
                                problems=e.problems, cycle=s)
        s["ended_at"] = iso(self.now())
        budget_info = {"limits": budgets.as_dict(), "usage": tracker.usage()}
        self.store.append_meta("CYCLE_ENDED", self.now(), cycle_id=cycle_id,
                               summary={k: s[k] for k in ("status", "submitted_new", "claimed", "succeeded",
                                                          "resumed", "failed_retry", "failed_final", "lease_lost",
                                                          "stop_reason")}, usage=budget_info["usage"])
        jobs = self.store.verify()["jobs"]
        path = report_mod.write(self.root, report_mod.build(s, jobs, budget_info))
        return self._result(s["status"], EXIT_OK, f"cycle {s['status'].lower()}", cycle=s, report=path)

    def _run_jobs(self, s, tracker) -> None:
        attempted = set()
        while True:
            if halt_state(self.root) is not None:
                raise IntegrityError(["integrity halt flag appeared during the cycle"])
            if pause_state(self.root) is not None:
                s.update(status="STOPPED_PAUSED", stop_reason="paused during the cycle")
                return
            reason = tracker.stop_reason()
            if reason:
                s.update(status="STOPPED_BUDGET", stop_reason=reason)
                return
            job = self.store.claim_next(self.owner, self.now(), self.lease_seconds, kinds=self.handlers,
                                        exclude=attempted)
            if job is None:
                return
            attempted.add(job["id"])
            tracker.claimed += 1
            s["claimed"] += 1
            stop = self._execute(job, tracker, s)
            if stop:
                s.update(status="STOPPED_BUDGET", stop_reason=stop)
                return

    def _verify_existing_output(self, job, path) -> str:
        try:
            with open(path, "rb") as f:
                raw = f.read()
            rec = json.loads(raw.decode("utf-8"))
            ok = (isinstance(rec, dict) and rec.get("job_id") == job["id"] and rec.get("kind") == job["kind"]
                  and rec.get("payload_sha256") == sha256_bytes(canonical(rec.get("payload")).encode()))
        except (OSError, ValueError, TypeError):
            ok = False
        if not ok:
            raise IntegrityError([f"existing output of job {job['id']} is not a valid output of that job"])
        return sha256_file(path)

    def _execute(self, job, tracker, s) -> Optional[str]:
        """Run one claimed job. Returns a budget stop reason, or None."""
        jid, token = job["id"], job["lease"]["token"]
        out = self.store.output_path(jid)
        resumed = os.path.lexists(out)
        try:
            if resumed:
                sha = self._verify_existing_output(job, out)
            else:
                payload = self.handlers[job["kind"]](JobContext(self, job))
                rec = {"schema": 1, "job_id": jid, "kind": job["kind"], "params": job["params"], "key": job["key"],
                       "payload": payload, "payload_sha256": sha256_bytes(canonical(payload).encode())}
                data = (canonical(rec) + "\n").encode("utf-8")
                tracker.check_write(len(data))
                try:
                    sha = write_once_bytes(out, data)
                except OutputExists:
                    resumed, sha = True, self._verify_existing_output(job, out)
        except IntegrityError:
            raise
        except BudgetExceeded as e:
            self.store.release(jid, token, self.now(), str(e))
            return str(e)
        except LeaseLost as e:
            self.store.interrupt(jid, self.now(), f"lease lost while running: {e}", token=token)
            s["lease_lost"] += 1
            return None
        except Exception as e:  # a job error is recorded and retried, never fatal to the engine
            after = self.store.fail(jid, token, self.now(), f"{e.__class__.__name__}: {e}")
            s["failed_retry" if after["state"] == "PENDING" else "failed_final"] += 1
            return None
        try:
            self.store.complete(jid, token, self.now(), sha, resumed)
        except LeaseLost as e:
            self.store.interrupt(jid, self.now(), f"lease lost before completion: {e}", token=token)
            s["lease_lost"] += 1
            return None
        s["succeeded"] += 1
        s["resumed"] += int(resumed)
        return None


# ------------------------------------------------------------------------------------- status (read-only)
def status(root: Optional[str] = None) -> Dict[str, Any]:
    root = os.path.abspath(root or default_root())
    out: Dict[str, Any] = {"root": root, "initialised": os.path.isdir(root), "paused": pause_state(root),
                           "halted": halt_state(root)}
    if not out["initialised"]:
        return out
    v = JobStore(root).verify()
    jobs = v.pop("jobs")
    counts: Dict[str, int] = {}
    for j in jobs.values():
        counts[j["state"]] = counts.get(j["state"], 0) + 1
    out.update(integrity={k: v[k] for k in ("ok", "problems", "notes", "events")}, job_counts=counts,
               running=[{"job_id": j["id"], "lease": j["lease"]} for j in jobs.values() if j["state"] == "RUNNING"],
               failed_final=[{"job_id": j["id"], "last_error": j["last_error"]} for j in jobs.values()
                             if j["state"] == "FAILED_FINAL"][:20])
    try:
        out["budgets"] = load_budgets(root).as_dict()
    except BudgetConfigError as e:
        out["budgets"] = {"error": str(e)}
    latest = os.path.join(root, report_mod.REPORTS_DIR, "LATEST.json")
    try:
        with open(latest, encoding="utf-8") as f:
            out["latest_report"] = json.load(f)
    except (OSError, ValueError):
        out["latest_report"] = None
    return out
