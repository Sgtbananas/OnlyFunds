"""Offline command line for the research engine (RL0). Run from the app folder:

    python -m core.research_engine.cli [--state-dir DIR] run-cycle [--cycle-key KEY] [--noop-jobs N]
    python -m core.research_engine.cli [--state-dir DIR] status | verify
    python -m core.research_engine.cli [--state-dir DIR] pause [--reason TEXT] | resume
    python -m core.research_engine.cli [--state-dir DIR] ack-halt --phrase "ACKNOWLEDGE INTEGRITY HALT"

- The default state directory is ``state/research_engine`` (or ``$OF2_STATE_DIR/research_engine``).
- ``run-cycle`` plans ``--noop-jobs`` no-op jobs keyed by ``--cycle-key`` (default: the UTC date), so running it
  twice with the same key creates no new jobs.
- Exchange-credential environment variables are removed first (the shadow task's ``strip_credentials``), and
  worker pools are capped by the budget (``LOKY_MAX_CPU_COUNT``) for this process only.
- Nothing is scheduled. Every command prints one JSON object; the exit code is in ``orchestrator`` (0 ok,
  9 another runner holds the lock, 10 crashed, 12 paused, 13 integrity halt, 14 invalid budgets, 15 refused).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

if __package__ in (None, ""):  # allow `python core/research_engine/cli.py`
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from core.research_engine import orchestrator as O  # noqa: E402
from core.research_engine.budgets import BudgetConfigError, load_budgets, worker_env  # noqa: E402
from core.research_engine.jobs import JobStore, shadow_task, utcnow  # noqa: E402

MAX_NOOP_JOBS = 1000


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="research_engine", description="Offline research engine (RL0, no-op jobs)")
    p.add_argument("--state-dir", default=None, help="engine root (default: state/research_engine)")
    sub = p.add_subparsers(dest="cmd", required=True)
    rc = sub.add_parser("run-cycle")
    rc.add_argument("--cycle-key", default=None)
    rc.add_argument("--noop-jobs", type=int, default=3)
    sub.add_parser("status")
    sub.add_parser("verify")
    pa = sub.add_parser("pause")
    pa.add_argument("--reason", default="")
    sub.add_parser("resume")
    ah = sub.add_parser("ack-halt")
    ah.add_argument("--phrase", required=True)
    return p


def _emit(obj) -> None:
    print(json.dumps(obj, indent=1, sort_keys=True, default=str))


def main(argv=None) -> int:
    removed = shadow_task().strip_credentials(os.environ)
    args = _parser().parse_args(argv)
    root = os.path.abspath(args.state_dir) if args.state_dir else O.default_root()
    try:
        if args.cmd == "run-cycle":
            if not 1 <= args.noop_jobs <= MAX_NOOP_JOBS:
                _emit({"status": "REFUSED", "message": f"--noop-jobs must be 1..{MAX_NOOP_JOBS}"})
                return O.EXIT_REFUSED
            try:
                os.environ.update(worker_env(load_budgets(root)))
            except BudgetConfigError:
                pass  # the cycle itself refuses with the reason
            key = args.cycle_key or utcnow().strftime("%Y-%m-%d")
            res = O.Orchestrator(root).run_cycle(O.noop_plan(key, args.noop_jobs))
            res["credential_variables_removed"] = len(removed)
            _emit(res)
            return res["exit_code"]
        if args.cmd == "status":
            _emit(O.status(root))
            return O.EXIT_OK
        if args.cmd == "verify":
            v = JobStore(root).verify()
            v.pop("jobs")
            _emit(v)
            return O.EXIT_OK if v["ok"] else O.EXIT_HALTED
        if args.cmd == "pause":
            res = O.pause(root, args.reason)
        elif args.cmd == "resume":
            res = O.resume(root)
        else:
            res = O.acknowledge_halt(root, args.phrase)
        _emit(res)
        return O.EXIT_OK if res["ok"] else O.EXIT_REFUSED
    except Exception as e:  # a crash leaves jobs RUNNING; the next cycle recovers them
        _emit({"status": "CRASHED", "error": f"{e.__class__.__name__}: {e}", "traceback": traceback.format_exc()})
        return O.EXIT_CRASHED


if __name__ == "__main__":
    sys.exit(main())
