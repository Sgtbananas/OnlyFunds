"""Per-cycle compute budgets for the research engine.

The defaults are the values PROPOSED for decision D-26 (at most 20 jobs per cycle, 2 hours of wall time, 4 workers,
2 GB of engine storage). D-26 has not been decided, so they are marked provisional. An optional ``budgets.json`` in
the engine root may only LOWER them; raising a limit needs a decided D-26 and a code change. An invalid
``budgets.json`` refuses the cycle (fail-closed); it never falls back to the defaults.

Enforcement (see ``orchestrator``):
- jobs: no new claim once ``max_jobs_per_cycle`` jobs have been claimed this cycle;
- wall time: no new claim once ``max_wall_seconds`` have passed since the cycle started;
- storage: no new claim while the engine root uses ``max_disk_bytes`` or more, and an output that would take it
  over the limit is not written (the job is released without using an attempt);
- workers: RL0 runs jobs one at a time. ``worker_env`` gives the environment that caps library worker pools
  (``LOKY_MAX_CPU_COUNT``, kept below the logical CPU count because loky's CPU probe hangs on this machine at 16).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, Optional

BUDGETS_FILE = "budgets.json"
PROVISIONAL_DEFAULTS = {
    "max_jobs_per_cycle": 20,
    "max_wall_seconds": 2 * 60 * 60,
    "max_workers": 4,
    "max_disk_bytes": 2 * 1024 ** 3,
}
DEFAULTS_STATUS = "provisional: proposed for D-26, not yet decided; budgets.json may only lower them"


class BudgetConfigError(ValueError):
    pass


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Budgets:
    max_jobs_per_cycle: int
    max_wall_seconds: int
    max_workers: int
    max_disk_bytes: int
    source: str
    status: str = DEFAULTS_STATUS

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def load_budgets(root: str) -> Budgets:
    path = os.path.join(root, BUDGETS_FILE)
    values = dict(PROVISIONAL_DEFAULTS)
    if not os.path.lexists(path):
        return Budgets(**values, source="defaults")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise BudgetConfigError(f"{BUDGETS_FILE} unreadable ({e.__class__.__name__})")
    if not isinstance(data, dict):
        raise BudgetConfigError(f"{BUDGETS_FILE} must be a JSON object")
    unknown = sorted(set(data) - set(PROVISIONAL_DEFAULTS))
    if unknown:
        raise BudgetConfigError(f"{BUDGETS_FILE}: unknown keys {unknown}")
    for k, v in data.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise BudgetConfigError(f"{BUDGETS_FILE}: {k} must be a positive integer")
        if v > PROVISIONAL_DEFAULTS[k]:
            raise BudgetConfigError(f"{BUDGETS_FILE}: {k}={v} is above the default {PROVISIONAL_DEFAULTS[k]}; "
                                    "budgets.json may only lower limits")
        values[k] = v
    return Budgets(**values, source=BUDGETS_FILE)


def dir_size(root: str) -> int:
    total = 0
    for d, _, files in os.walk(root):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(d, fn))
            except OSError:
                pass
    return total


def worker_env(b: Budgets, cpu_count: Optional[int] = None) -> Dict[str, str]:
    cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 2)
    return {"LOKY_MAX_CPU_COUNT": str(max(1, min(b.max_workers, cpus - 1)))}


class BudgetTracker:
    def __init__(self, budgets: Budgets, root: str, mono_fn):
        self.b, self.root, self.mono = budgets, root, mono_fn
        self.started = mono_fn()
        self.claimed = 0

    def elapsed(self) -> float:
        return self.mono() - self.started

    def stop_reason(self) -> Optional[str]:
        """Why no further job may be claimed this cycle, or None."""
        if self.claimed >= self.b.max_jobs_per_cycle:
            return f"job budget reached ({self.claimed} of {self.b.max_jobs_per_cycle} this cycle)"
        if self.elapsed() >= self.b.max_wall_seconds:
            return f"wall-time budget reached ({self.elapsed():.0f}s of {self.b.max_wall_seconds}s)"
        used = dir_size(self.root)
        if used >= self.b.max_disk_bytes:
            return f"storage budget reached ({used} of {self.b.max_disk_bytes} bytes)"
        return None

    def check_write(self, nbytes: int) -> None:
        used = dir_size(self.root)
        if used + nbytes > self.b.max_disk_bytes:
            raise BudgetExceeded(f"storage budget: writing {nbytes} bytes would use {used + nbytes} of "
                                 f"{self.b.max_disk_bytes}")

    def usage(self) -> Dict[str, object]:
        return {"jobs_claimed": self.claimed, "wall_seconds": round(self.elapsed(), 3),
                "disk_bytes": dir_size(self.root), "workers": 1}
