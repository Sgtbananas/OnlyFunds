"""One shared GPU lease for research jobs on this machine (RESEARCH ONLY; no orders, no keys, no market data).

The local assistant (``local_ai``) and research training (``compute_device``) take the same lease, so one job uses
the GPU at a time. ``local_ai`` re-exports ``GpuLease``, ``gpu_status`` and ``compute_processes`` from here with its
own error types, so the assistant's interface is unchanged.

**The lease** (``GpuLease``)
- An OS lock file (msvcrt / fcntl through ``instance_lock``): one holder across processes, released on an exception
  inside the job and by the operating system when the holder dies.
- Free VRAM (``nvidia-smi``) must cover the declared need plus a reserve. This is an admission check, not a hard
  cap: nothing here can stop a running job from allocating more.
- Another Python process holding a CUDA context counts as a GPU job in progress.
- ``device`` says what was granted: ``cuda``, or ``cpu`` when ``allow_cpu`` permits that; otherwise ``GpuBusy``.
- The record keeps the decision, its reason and the VRAM before and after. The time budget is cooperative
  (``check_time``); a fit that is already running cannot be interrupted.

**Stricter checks, used for training** (``training_lease``; off by default, so the assistant is unchanged)
- ``allow_cpu=False``: a declared CUDA job is refused, never moved to the CPU.
- An Ollama process holding a GPU context, and any model the local runtime reports as loaded (``/api/ps`` on the
  loopback interface), count as GPU users.
- The quiet window: no GPU job between 11:15 and 12:45 Sydney time. The nightly explorer (12:00) and the shadow
  update (11:30) do not take this lease, so the lease keeps clear of them instead.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import pytz

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

from core.research_engine.jobs import instance_lock, iso, utcnow  # noqa: E402

DEFAULT_GPU_LOCK = os.path.join(APP, "state", "gpu", "gpu.lock")
VRAM_RESERVE_MIB = 1024             # left for the desktop and other applications
RUNTIME_PS_URL = "http://127.0.0.1:11434/api/ps"
PYTHON_PROCESS = re.compile(r"(?i)python[w]?(\.exe)?$")
OLLAMA_PROCESS = re.compile(r"(?i)(^|[\\/])ollama[^\\/]*$")
QUIET_ZONE = "Australia/Sydney"
QUIET_FROM, QUIET_TO = (11, 15), (12, 45)            # local wall-clock, start inclusive, end exclusive


class GpuBusy(RuntimeError):
    """The GPU cannot be granted now (held, in use, short of VRAM, absent, or inside the quiet window)."""


class LeaseTimeout(RuntimeError):
    """The lease's time budget is spent."""


# ---------------------------------------------------------------------------------------------- what the GPU is doing
def _smi(args: List[str], run=subprocess.run) -> Optional[str]:
    try:
        r = run(["nvidia-smi"] + args, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def gpu_status(run=subprocess.run) -> Optional[Dict[str, Any]]:
    out = _smi(["--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
                "--format=csv,noheader,nounits"], run)
    if not out or not out.strip():
        return None
    parts = [x.strip() for x in out.strip().splitlines()[0].split(",")]
    try:
        return {"name": parts[0], "total_mib": int(float(parts[1])), "used_mib": int(float(parts[2])),
                "free_mib": int(float(parts[3])), "driver": parts[4]}
    except (IndexError, ValueError):
        return None


def compute_processes(run=subprocess.run) -> List[Dict[str, Any]]:
    out = _smi(["--query-compute-apps=pid,process_name", "--format=csv,noheader"], run) or ""
    procs = []
    for line in out.splitlines():
        bits = [x.strip() for x in line.split(",", 1)]
        if len(bits) == 2 and bits[0].isdigit():
            procs.append({"pid": int(bits[0]), "name": bits[1]})
    return procs


def runtime_loaded(opener=None, timeout: float = 3.0) -> List[str]:
    """Models the local runtime reports as loaded (``/api/ps``, loopback only, never an environment proxy).
    Nothing listening means nothing loaded. An answer that cannot be read counts as a loaded model."""
    opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(RUNTIME_PS_URL, timeout=timeout) as r:
            doc = json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        return [f"unreadable (/api/ps answered {e.code})"]
    except (urllib.error.URLError, OSError):
        return []
    except ValueError:
        return ["unreadable (/api/ps was not JSON)"]
    models = doc.get("models") if isinstance(doc, dict) else None
    if models is None:
        return [] if isinstance(doc, dict) else ["unreadable (/api/ps had an unexpected shape)"]
    return [str(m.get("name") or m.get("model") or "unnamed") if isinstance(m, dict) else "unnamed" for m in models]


def quiet_window_reason(now: Optional[datetime] = None) -> str:
    """Why no GPU job may start now, or '' outside the quiet window. ``now`` is an aware time (default: the clock)."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("the quiet-window check needs a time with a zone")
    local = now.astimezone(pytz.timezone(QUIET_ZONE))
    if QUIET_FROM <= (local.hour, local.minute) < QUIET_TO:
        return (f"inside the quiet window {QUIET_FROM[0]:02d}:{QUIET_FROM[1]:02d}-{QUIET_TO[0]:02d}:{QUIET_TO[1]:02d} "
                f"{QUIET_ZONE} (now {local.strftime('%H:%M')}): the nightly explorer and the shadow update run then "
                f"and do not take the lease")
    return ""


# ---------------------------------------------------------------------------------------------- the lease
class GpuLease:
    """Exclusive, budgeted use of the GPU for one bounded job. ``device`` says what was actually granted."""
    busy_error = GpuBusy
    timeout_error = LeaseTimeout

    def __init__(self, lock_path: str = DEFAULT_GPU_LOCK, need_mib: int = 0,
                 reserve_mib: int = VRAM_RESERVE_MIB, time_budget_s: float = 1800.0, allow_cpu: bool = True,
                 lock_wait_s: float = 2.0, status_fn=gpu_status, procs_fn=compute_processes,
                 count_runtime_processes: bool = False, loaded_fn: Optional[Callable[[], List[str]]] = None,
                 window_fn: Optional[Callable[[], str]] = None):
        self.lock_path, self.need, self.reserve = lock_path, int(need_mib), int(reserve_mib)
        self.time_budget_s, self.allow_cpu, self.lock_wait_s = float(time_budget_s), allow_cpu, lock_wait_s
        self.status_fn, self.procs_fn = status_fn, procs_fn
        self.count_runtime_processes, self.loaded_fn, self.window_fn = count_runtime_processes, loaded_fn, window_fn
        self.record: Dict[str, Any] = {}
        self._lock = None
        self._deadline = 0.0

    def __enter__(self) -> "GpuLease":
        lock = instance_lock(self.lock_path)
        end = time.monotonic() + self.lock_wait_s
        while not lock.acquire():
            if time.monotonic() >= end:
                raise self.busy_error(f"another GPU job holds {self.lock_path}")
            time.sleep(0.05)
        self._lock = lock
        try:
            self._decide()
        except BaseException:
            lock.release()
            self._lock = None
            raise
        self._deadline = time.monotonic() + self.time_budget_s
        return self

    def _decide(self) -> None:
        st = self.status_fn()
        procs = [p for p in self.procs_fn() if p["pid"] != os.getpid()]
        others = [p for p in procs if PYTHON_PROCESS.search(p["name"])]
        rec = {"acquired_utc": iso(utcnow()), "lock": self.lock_path, "need_mib": self.need,
               "reserve_mib": self.reserve, "gpu": st, "other_cuda_python_processes": others,
               "time_budget_s": self.time_budget_s}
        runtimes: List[Dict[str, Any]] = []
        loaded: List[str] = []
        window = ""
        if self.count_runtime_processes:
            runtimes = [p for p in procs if OLLAMA_PROCESS.search(p["name"])]
            rec["other_runtime_processes"] = runtimes
        if self.loaded_fn is not None:
            loaded = list(self.loaded_fn())
            rec["runtime_loaded_models"] = loaded
        if self.window_fn is not None:
            window = self.window_fn() or ""
            rec["quiet_window"] = window or None
        if st is None:
            reason = "no NVIDIA GPU or nvidia-smi found"
        elif window:
            reason = window
        elif others:
            reason = f"another Python process holds a CUDA context ({others[0]['pid']}): a GPU job is running"
        elif runtimes:
            reason = f"a local model runtime process holds a GPU context ({runtimes[0]['pid']}, {runtimes[0]['name']})"
        elif loaded:
            reason = f"the local model runtime has a model loaded ({loaded[0]})"
        elif st["free_mib"] - self.reserve < self.need:
            reason = f"free VRAM {st['free_mib']} MiB minus reserve {self.reserve} is below the need {self.need}"
        else:
            reason = ""
        if not reason:
            rec.update(device="cuda", reason="enough free VRAM and no other GPU job")
        elif self.allow_cpu:
            rec.update(device="cpu", reason="CPU instead of the GPU: " + reason)
        else:
            raise self.busy_error(reason)
        self.record = rec

    @property
    def device(self) -> str:
        return self.record.get("device", "cpu")

    def remaining_s(self) -> float:
        return self._deadline - time.monotonic()

    def check_time(self) -> None:
        if self.remaining_s() <= 0:
            raise self.timeout_error(f"the GPU lease's time budget of {self.time_budget_s}s is spent")

    def __exit__(self, *exc) -> None:
        st = self.status_fn()
        self.record.update(released_utc=iso(utcnow()), gpu_after=st)
        if self._lock is not None:
            self._lock.release()
            self._lock = None


def training_lease(need_mib: int, lock_path: str = DEFAULT_GPU_LOCK, reserve_mib: int = VRAM_RESERVE_MIB,
                   time_budget_s: float = 1800.0, lock_wait_s: float = 2.0, status_fn=gpu_status,
                   procs_fn=compute_processes, loaded_fn: Callable[[], List[str]] = runtime_loaded,
                   window_fn: Callable[[], str] = quiet_window_reason) -> GpuLease:
    """The lease for a declared CUDA training job: never the CPU instead, model-runtime processes and loaded
    models count as GPU users, and nothing starts inside the quiet window."""
    return GpuLease(lock_path, need_mib=need_mib, reserve_mib=reserve_mib, time_budget_s=time_budget_s,
                    allow_cpu=False, lock_wait_s=lock_wait_s, status_fn=status_fn, procs_fn=procs_fn,
                    count_runtime_processes=True, loaded_fn=loaded_fn, window_fn=window_fn)
