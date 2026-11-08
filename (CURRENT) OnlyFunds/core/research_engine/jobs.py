"""Persistent research job store: append-only, hash-chained event log plus an atomic snapshot.

Layout (inside the engine root, by default ``state/research_engine/``):
- ``jobs.jsonl``: one JSON event per line. Each line stores ``seq`` (1, 2, ...) and the SHA-256 of the previous
  line (``prev_sha256``; the first line uses 64 zeros), the scheme of ``research/hypotheses.py``. Editing,
  reordering or deleting an earlier line breaks the chain. The log is the authority.
- ``state.json``: a snapshot of the job table rebuilt from the log (``seq``, ``chain_head``, ``jobs``), written
  atomically after every change. It must agree with a replay of the log up to its ``seq``. A snapshot behind the
  log (a crash between the two writes) is refreshed; a snapshot ahead of the log means lines were removed.
- ``outputs/<job id>.json``: each job's output, written once (temporary file, fsync, then an exclusive link) and
  never overwritten. The SHA-256 of the file is recorded when the job succeeds.
- ``store.lock``: a short exclusive lock held for every read-modify-write, so claims are atomic even between
  processes.

Job states: PENDING -> RUNNING -> SUCCEEDED, or back to PENDING (retry) / FAILED_FINAL.
- A job id is derived from (kind, params, key), so submitting the same job twice creates nothing new.
- A claim records an owner, a random token and a lease expiry. Heartbeat, completion and failure must present the
  current token; completion is also refused once the lease has expired (``LeaseLost``).
- ``recover`` marks RUNNING jobs whose lease expired, or whose runner is known to be gone, INTERRUPTED. They are
  retried until ``max_attempts`` claims have been used, then FAILED_FINAL.

Reused: the instance lock of ``research/shadow_task.py`` (loaded from its file; that module is not changed).
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import json
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCHEMA_VERSION = 1
GENESIS = "0" * 64
JOBS_FILE = "jobs.jsonl"
SNAPSHOT_FILE = "state.json"
OUTPUTS_DIR = "outputs"
STORE_LOCK_FILE = "store.lock"

PENDING, RUNNING, SUCCEEDED, FAILED_FINAL = "PENDING", "RUNNING", "SUCCEEDED", "FAILED_FINAL"
JOB_STATES = (PENDING, RUNNING, SUCCEEDED, FAILED_FINAL)
JOB_EVENTS = ("SUBMITTED", "CLAIMED", "HEARTBEAT", "SUCCEEDED", "FAILED", "INTERRUPTED", "RELEASED")
META_EVENTS = ("CYCLE_STARTED", "CYCLE_ENDED", "HALT_ACKNOWLEDGED")
EVENT_TYPES = JOB_EVENTS + META_EVENTS
DEFAULT_MAX_ATTEMPTS = 3


class IntegrityError(RuntimeError):
    """The persisted record is not trustworthy; the engine must halt."""

    def __init__(self, problems):
        self.problems = list(problems) if isinstance(problems, (list, tuple)) else [str(problems)]
        super().__init__("; ".join(self.problems))


class StoreBusy(RuntimeError):
    """The store lock could not be obtained in time."""


class LeaseLost(RuntimeError):
    """The caller no longer holds the job's lease (expired, or the token is not the current one)."""


class Refused(RuntimeError):
    """An operation that is not allowed in the job's current state."""


# --------------------------------------------------------------------------------------------- reused pieces
_SHADOW_TASK = None


def shadow_task():
    """``research/shadow_task.py`` loaded from its file (``research`` is not a package). Its top level imports
    only the standard library and has no side effects."""
    global _SHADOW_TASK
    if _SHADOW_TASK is None:
        path = os.path.join(APP_ROOT, "research", "shadow_task.py")
        spec = importlib.util.spec_from_file_location("_of2_shadow_task_for_research_engine", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SHADOW_TASK = mod
    return _SHADOW_TASK


def instance_lock(path):
    return shadow_task().InstanceLock(path)


@contextlib.contextmanager
def held_lock(path, timeout=30.0, poll=0.005):
    """Blocking wrapper around the non-blocking instance lock."""
    lock = instance_lock(path)
    deadline = time.monotonic() + timeout
    while not lock.acquire():
        if time.monotonic() >= deadline:
            raise StoreBusy(f"store lock {path} not obtained within {timeout}s")
        time.sleep(poll)
    try:
        yield
    finally:
        lock.release()


# --------------------------------------------------------------------------------------------- helpers
def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    with open(path, "rb") as f:
        return sha256_bytes(f.read())


def digest_line(line: str) -> str:
    return sha256_bytes(line.encode("utf-8"))


def job_id_for(kind: str, params: Dict[str, Any], key: str) -> str:
    return "J-" + sha256_bytes(canonical({"kind": kind, "params": params, "key": key}).encode())[:24]


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")


def parse_iso(s) -> Optional[datetime]:
    try:
        dt = datetime.fromisoformat(str(s))
    except (TypeError, ValueError):
        return None
    return dt if dt.tzinfo is not None else None


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def atomic_write_json(path, obj) -> None:
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class OutputExists(RuntimeError):
    pass


def write_once_bytes(path, data: bytes) -> str:
    """Write ``data`` to ``path`` only if ``path`` does not exist. The final name appears only after the content is
    complete on disk (temporary file, fsync, exclusive hard link), so a crash never leaves a partial output."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    except FileExistsError:
        raise OutputExists(path)
    finally:
        os.remove(tmp)
    return sha256_bytes(data)


# --------------------------------------------------------------------------------------------- log and replay
def read_log(path) -> Tuple[List[Dict[str, Any]], str, List[str]]:
    """Return (events, chain head, problems). Reading stops at the first broken line."""
    if not os.path.lexists(path):
        return [], GENESIS, []
    try:
        with open(path, "rb") as f:
            raw = f.read()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as e:
        return [], GENESIS, [f"{JOBS_FILE}: unreadable ({e.__class__.__name__})"]
    problems: List[str] = []
    if raw and not raw.endswith(b"\n"):
        problems.append(f"{JOBS_FILE}: last line is incomplete (torn write or truncation)")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    events, prev = [], GENESIS
    for i, line in enumerate(lines, 1):
        try:
            e = json.loads(line)
        except ValueError:
            problems.append(f"{JOBS_FILE} line {i}: not valid JSON")
            break
        if not isinstance(e, dict):
            problems.append(f"{JOBS_FILE} line {i}: not a JSON object")
            break
        if e.get("prev_sha256") != prev:
            problems.append(f"{JOBS_FILE} line {i}: chain broken (prev_sha256 mismatch)")
            break
        if e.get("seq") != i:
            problems.append(f"{JOBS_FILE} line {i}: sequence number {e.get('seq')!r}, expected {i}")
            break
        if e.get("type") not in EVENT_TYPES:
            problems.append(f"{JOBS_FILE} line {i}: unknown event type {e.get('type')!r}")
            break
        prev = digest_line(line)
        events.append(e)
    return events, prev, problems


def apply_event(jobs: Dict[str, Dict[str, Any]], e: Dict[str, Any]) -> Optional[str]:
    """Apply one event to the job table. Returns a problem string if the event is not valid in the current state."""
    t, jid, seq = e["type"], e.get("job_id"), e["seq"]
    if t in META_EVENTS:
        return None
    if t == "SUBMITTED":
        if jid in jobs:
            return f"event {seq}: job {jid} submitted twice"
        if jid != job_id_for(e.get("kind"), e.get("params"), e.get("key")):
            return f"event {seq}: job id does not match its kind, params and key"
        jobs[jid] = {"id": jid, "kind": e["kind"], "params": e["params"], "key": e["key"], "state": PENDING,
                     "attempts": 0, "max_attempts": int(e["max_attempts"]), "lease": None, "output_sha256": None,
                     "resumed": False, "last_error": None, "interruptions": 0, "submitted_seq": seq}
        return None
    job = jobs.get(jid)
    if job is None:
        return f"event {seq}: {t} for unknown job {jid}"
    lease = job["lease"]
    if t == "CLAIMED":
        if job["state"] != PENDING:
            return f"event {seq}: claim of {jid} in state {job['state']}"
        job.update(state=RUNNING, attempts=job["attempts"] + 1,
                   lease={"owner": e["owner"], "token": e["token"], "expires_at": e["expires_at"]})
        return None
    if job["state"] != RUNNING or lease is None:
        return f"event {seq}: {t} for {jid} in state {job['state']}"
    if t != "INTERRUPTED" and e.get("token") != lease["token"]:
        return f"event {seq}: {t} for {jid} with a token that is not the current lease"
    if t == "HEARTBEAT":
        lease["expires_at"] = e["expires_at"]
    elif t == "SUCCEEDED":
        job.update(state=SUCCEEDED, lease=None, output_sha256=e["output_sha256"], resumed=bool(e.get("resumed")))
    elif t in ("FAILED", "INTERRUPTED"):
        retry = bool(e["retry"])
        if retry and job["attempts"] >= job["max_attempts"]:
            return f"event {seq}: retry recorded for {jid} after its last attempt"
        job.update(state=PENDING if retry else FAILED_FINAL, lease=None, last_error=e.get("reason"))
        if t == "INTERRUPTED":
            job["interruptions"] += 1
    elif t == "RELEASED":
        job.update(state=PENDING, lease=None, attempts=job["attempts"] - 1, last_error=e.get("reason"))
    return None


def replay(events: Iterable[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    jobs: Dict[str, Dict[str, Any]] = {}
    for e in events:
        try:
            problem = apply_event(jobs, e)
        except (KeyError, TypeError, ValueError) as exc:
            problem = f"event {e.get('seq')}: malformed {e.get('type')} ({exc.__class__.__name__})"
        if problem:
            return jobs, [problem]
    return jobs, []


# --------------------------------------------------------------------------------------------- the store
class JobStore:
    def __init__(self, root: str, lock_timeout: float = 30.0):
        self.root = os.path.abspath(root)
        self.log_path = os.path.join(self.root, JOBS_FILE)
        self.snapshot_path = os.path.join(self.root, SNAPSHOT_FILE)
        self.outputs_dir = os.path.join(self.root, OUTPUTS_DIR)
        self.lock_path = os.path.join(self.root, STORE_LOCK_FILE)
        self.lock_timeout = lock_timeout

    def output_path(self, job_id: str) -> str:
        return os.path.join(self.outputs_dir, f"{job_id}.json")

    # ----- reading
    def load(self) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], str, List[str]]:
        events, head, problems = read_log(self.log_path)
        jobs, replay_problems = replay(events)
        return events, jobs, head, problems + replay_problems

    def _snapshot_problems(self, events, head) -> Tuple[List[str], List[str]]:
        """(problems, notes) for state.json against the log."""
        if not os.path.lexists(self.snapshot_path):
            return [], (["state.json missing; rebuilt from the log on the next change"] if events else [])
        try:
            with open(self.snapshot_path, encoding="utf-8") as f:
                snap = json.load(f)
        except (OSError, ValueError) as e:
            return [f"state.json unreadable ({e.__class__.__name__})"], []
        if not isinstance(snap, dict) or not isinstance(snap.get("seq"), int) or not isinstance(snap.get("jobs"), dict):
            return ["state.json is not a valid snapshot"], []
        seq = snap["seq"]
        if seq > len(events) or seq < 0:
            return [f"state.json records {seq} events but the log has {len(events)} (log lines removed)"], []
        jobs, _ = replay(events[:seq])
        # chain head after the first `seq` events = digest of line `seq` = prev_sha256 of line `seq + 1`
        expected_head = events[seq]["prev_sha256"] if seq < len(events) else head
        if snap.get("chain_head") != expected_head:
            return ["state.json chain head does not match the log"], []
        if json.loads(canonical(jobs)) != snap["jobs"]:
            return ["state.json job table does not match a replay of the log"], []
        notes = [f"state.json is {len(events) - seq} event(s) behind the log; refreshed on the next change"] \
            if seq < len(events) else []
        return [], notes

    def _output_problems(self, jobs) -> List[str]:
        problems = []
        for job in jobs.values():
            if job["state"] != SUCCEEDED:
                continue
            path = self.output_path(job["id"])
            if not os.path.isfile(path):
                problems.append(f"output of succeeded job {job['id']} is missing")
            elif sha256_file(path) != job["output_sha256"]:
                problems.append(f"output of succeeded job {job['id']} does not match its recorded hash")
        return problems

    def verify(self) -> Dict[str, Any]:
        """Read-only integrity check. Takes the store lock only if the lock file already exists."""
        if not os.path.isdir(self.root):
            return {"ok": True, "problems": [], "notes": ["not initialised"], "events": 0, "jobs": {}}
        ctx = held_lock(self.lock_path, self.lock_timeout) if os.path.exists(self.lock_path) \
            else contextlib.nullcontext()
        with ctx:
            events, jobs, head, problems = self.load()
            snap_problems, notes = self._snapshot_problems(events, head) if not problems else ([], [])
            problems = problems + snap_problems
            if not problems:
                problems += self._output_problems(jobs)
        return {"ok": not problems, "problems": problems, "notes": notes, "events": len(events),
                "chain_head": head, "jobs": jobs}

    # ----- writing
    def _write_snapshot(self, jobs, seq, head, now) -> None:
        atomic_write_json(self.snapshot_path, {"schema": SCHEMA_VERSION, "seq": seq, "chain_head": head,
                                               "updated_at": iso(now), "jobs": json.loads(canonical(jobs))})

    def _mutate(self, now: datetime, fn: Callable[[Dict[str, Dict[str, Any]]], Tuple[List[Dict[str, Any]], Any]]):
        """Under the store lock: load and verify, let ``fn`` decide the new events, append them, refresh state.json."""
        os.makedirs(self.root, exist_ok=True)
        with held_lock(self.lock_path, self.lock_timeout):
            events, jobs, head, problems = self.load()
            stale_snapshot = False
            if not problems:
                snap_problems, notes = self._snapshot_problems(events, head)
                problems, stale_snapshot = snap_problems, bool(notes)
            if problems:
                raise IntegrityError(problems)
            new_events, result = fn(jobs)
            if new_events:
                seq, lines = len(events), []
                for ev in new_events:
                    seq += 1
                    record = {"seq": seq, "time": iso(now), **ev, "prev_sha256": head}
                    problem = apply_event(jobs, record)
                    if problem:
                        raise Refused(problem)
                    line = canonical(record)
                    head = digest_line(line)
                    lines.append(line)
                with open(self.log_path, "ab") as f:
                    f.write(("\n".join(lines) + "\n").encode("utf-8"))
                    f.flush()
                    os.fsync(f.fileno())
                events_len = seq
            else:
                events_len = len(events)
            if new_events or stale_snapshot:
                self._write_snapshot(jobs, events_len, head, now)
            return result

    def submit(self, kind: str, params: Dict[str, Any], key: str, now: datetime,
               max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> Tuple[Dict[str, Any], bool]:
        """Idempotent: the same (kind, params, key) always maps to the same job; resubmitting creates nothing."""
        if not isinstance(kind, str) or not kind or not isinstance(key, str) or not key:
            raise ValueError("kind and key must be non-empty strings")
        if not isinstance(params, dict):
            raise ValueError("params must be a JSON object")
        canonical(params)  # must be serialisable
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        jid = job_id_for(kind, params, key)

        def fn(jobs):
            if jid in jobs:
                return [], (copy.deepcopy(jobs[jid]), False)
            return [{"type": "SUBMITTED", "job_id": jid, "kind": kind, "params": params, "key": key,
                     "max_attempts": max_attempts}], None

        result = self._mutate(now, fn)
        if result is not None:
            return result
        return self.get(jid), True

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Read one job under the store lock, so a concurrent append is never seen half-written."""
        ctx = held_lock(self.lock_path, self.lock_timeout) if os.path.exists(self.lock_path) \
            else contextlib.nullcontext()
        with ctx:
            _, jobs, _, problems = self.load()
        if problems:
            raise IntegrityError(problems)
        job = jobs.get(job_id)
        return copy.deepcopy(job) if job else None

    def claim_next(self, owner: str, now: datetime, lease_seconds: float,
                   kinds: Optional[Iterable[str]] = None,
                   exclude: Iterable[str] = ()) -> Optional[Dict[str, Any]]:
        """Atomically claim the oldest PENDING job (of an allowed kind, not in ``exclude``). Returns the job with its
        lease, or None."""
        allowed = None if kinds is None else set(kinds)
        skip = set(exclude)
        token = uuid.uuid4().hex
        expires = iso(now + timedelta(seconds=lease_seconds))

        def fn(jobs):
            ready = sorted((j for j in jobs.values() if j["state"] == PENDING and j["id"] not in skip
                            and (allowed is None or j["kind"] in allowed)), key=lambda j: j["submitted_seq"])
            if not ready:
                return [], None
            jid = ready[0]["id"]
            return [{"type": "CLAIMED", "job_id": jid, "owner": owner, "token": token,
                     "expires_at": expires}], jid

        jid = self._mutate(now, fn)
        return self.get(jid) if jid else None

    def _require_lease(self, jobs, job_id, token, now=None):
        job = jobs.get(job_id)
        if job is None or job["state"] != RUNNING or not job["lease"] or job["lease"]["token"] != token:
            raise LeaseLost(f"{job_id}: the caller does not hold the current lease")
        if now is not None:
            exp = parse_iso(job["lease"]["expires_at"])
            if exp is None or now >= exp:
                raise LeaseLost(f"{job_id}: lease expired at {job['lease']['expires_at']}")
        return job

    def heartbeat(self, job_id: str, token: str, now: datetime, lease_seconds: float) -> str:
        expires = iso(now + timedelta(seconds=lease_seconds))

        def fn(jobs):
            self._require_lease(jobs, job_id, token, now)
            return [{"type": "HEARTBEAT", "job_id": job_id, "token": token, "expires_at": expires}], expires

        return self._mutate(now, fn)

    def complete(self, job_id: str, token: str, now: datetime, output_sha256: str, resumed: bool = False) -> None:
        def fn(jobs):
            self._require_lease(jobs, job_id, token, now)
            return [{"type": "SUCCEEDED", "job_id": job_id, "token": token, "output_sha256": output_sha256,
                     "resumed": bool(resumed)}], None

        self._mutate(now, fn)

    def fail(self, job_id: str, token: str, now: datetime, reason: str, retryable: bool = True) -> Dict[str, Any]:
        def fn(jobs):
            job = self._require_lease(jobs, job_id, token)
            retry = bool(retryable) and job["attempts"] < job["max_attempts"]
            return [{"type": "FAILED", "job_id": job_id, "token": token, "reason": str(reason)[:500],
                     "retry": retry}], None

        self._mutate(now, fn)
        return self.get(job_id)

    def release(self, job_id: str, token: str, now: datetime, reason: str) -> None:
        """Give a claimed job back without using up an attempt (for example, a budget stop before it ran)."""
        def fn(jobs):
            self._require_lease(jobs, job_id, token)
            return [{"type": "RELEASED", "job_id": job_id, "token": token, "reason": str(reason)[:500]}], None

        self._mutate(now, fn)

    def interrupt(self, job_id: str, now: datetime, reason: str, token: Optional[str] = None) -> bool:
        """Mark a RUNNING job INTERRUPTED. With ``token``, only if that lease is still the current one."""
        def fn(jobs):
            job = jobs.get(job_id)
            if job is None or job["state"] != RUNNING or (token is not None and job["lease"]["token"] != token):
                return [], False
            return [{"type": "INTERRUPTED", "job_id": job_id, "reason": str(reason)[:500],
                     "retry": job["attempts"] < job["max_attempts"], "lease": job["lease"]}], True

        return self._mutate(now, fn)

    def recover(self, now: datetime, runner_gone: bool) -> List[Dict[str, Any]]:
        """Mark stale RUNNING jobs INTERRUPTED: every one when ``runner_gone`` (the caller holds the single runner
        lock, so no live runner owns them), otherwise only those whose lease has expired."""
        def fn(jobs):
            new, out = [], []
            for job in sorted(jobs.values(), key=lambda j: j["submitted_seq"]):
                if job["state"] != RUNNING:
                    continue
                exp = parse_iso(job["lease"]["expires_at"])
                expired = exp is None or now >= exp
                if not (runner_gone or expired):
                    continue
                reason = "lease expired" if expired else "runner no longer running (single-runner lock is free)"
                new.append({"type": "INTERRUPTED", "job_id": job["id"], "reason": reason,
                            "retry": job["attempts"] < job["max_attempts"], "lease": job["lease"]})
                out.append({"job_id": job["id"], "reason": reason,
                            "retry": job["attempts"] < job["max_attempts"]})
            return new, out

        return self._mutate(now, fn)

    def append_meta(self, event_type: str, now: datetime, **data) -> None:
        if event_type not in META_EVENTS:
            raise ValueError(f"not a meta event: {event_type}")
        self._mutate(now, lambda jobs: ([{"type": event_type, **data}], None))
