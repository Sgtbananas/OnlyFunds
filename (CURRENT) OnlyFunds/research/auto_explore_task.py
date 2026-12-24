"""Unattended nightly run of the exploration research (research-only, offline).

    python research/auto_explore_task.py [--state-dir DIR] [--data-dir DIR] [--device auto|cpu|cuda]
                                         [--universe-file FILE] [--budget N] [--nightly-trials N]

Meant for Windows Task Scheduler (``research/register_explore_task.ps1``); it can also be run by hand.
One invocation serves one research run: the default 25 coins, or, with ``--universe-file`` and that universe's
own ``--state-dir``, a wider point-in-time universe. ``--budget`` and ``--nightly-trials`` replace the defaults
below for that run (a wider universe costs more to recompute, so it gets a smaller budget).
Each run:
1. removes exchange-credential environment variables from its own process (it needs none and passes none on);
2. starts ``research/auto_explore.py run-cycle`` as a CHILD process, keyed by the UTC date, asking for
   ``NIGHTLY_RANDOM_TRIALS`` new seeded trials, or fewer once the register nears ``TOTAL_TRIAL_BUDGET``. The data
   never changes (bars up to 2024-12-31), so searching it for ever would only raise the multiple-testing bar: when
   the budget is spent the run registers nothing new and only re-reports;
3. on Mondays (UTC) also starts ``verify``, which recomputes every trial from scratch;
4. appends one line to ``task/task_journal.jsonl``, keeps the child's output in ``task/logs/``, and rewrites
   ``task/HEALTH_LATEST.json`` (level ``OK``, ``SURVIVOR`` or ``FAILED``).

A ``SURVIVOR`` is a candidate for frozen forward shadow tracking, to be reviewed by a person. This wrapper never
promotes, trades, schedules or changes anything: it imports only the standard library, never imports the research
module (it runs it as a child), opens no network connection and holds no credentials. A second instance started
while one is running exits with code 9 (the cycle's own lock refuses it).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODULE = os.path.join(HERE, "auto_explore.py")
NIGHTLY_RANDOM_TRIALS = 25
TOTAL_TRIAL_BUDGET = 1000
VERIFY_WEEKDAY = 0                      # Monday (UTC)
CYCLE_TIMEOUT_S, VERIFY_TIMEOUT_S = 3 * 3600, 4 * 3600
CREDENTIAL_ENV_PREFIXES = ("COINEX_", "BINANCE_API", "BINANCE_SECRET", "OKX_API", "API_KEY", "API_SECRET")
EXIT_OK, EXIT_LOCKED, EXIT_FAILED, EXIT_SURVIVOR = 0, 9, 10, 11


def strip_credentials(env):
    removed = sorted(k for k in env if k.upper().startswith(CREDENTIAL_ENV_PREFIXES))
    for k in removed:
        del env[k]
    return removed


def registered_trials(state_dir):
    path = os.path.join(state_dir, "register.jsonl")
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip() and json.loads(line).get("kind") == "trial")


def trials_to_request(already, nightly=NIGHTLY_RANDOM_TRIALS, budget=TOTAL_TRIAL_BUDGET):
    return max(0, min(nightly, budget - already))


def _write_json(path, obj):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _child(cmd, timeout, env, log_path):
    """(exit code or None on timeout, parsed JSON from stdout or None, seconds). Output is kept in ``log_path``."""
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                           env=env, cwd=ROOT)
        code, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        code, out, err = None, e.stdout or "", (e.stderr or "") + f"\nTIMEOUT after {timeout}s"
        out = out if isinstance(out, str) else out.decode("utf-8", "replace")
        err = err if isinstance(err, str) else err.decode("utf-8", "replace")
    with open(log_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"$ {' '.join(cmd)}\nexit {code}\n--- stdout ---\n{out}\n--- stderr ---\n{err}\n")
    try:
        doc = json.loads(out)
    except ValueError:
        doc = None
    return code, doc if isinstance(doc, dict) else None, round(time.monotonic() - t0, 1)


def run(argv=None, now=None, child_command=None, environ=None):
    ap = argparse.ArgumentParser(prog="auto_explore_task")
    ap.add_argument("--state-dir", default=os.path.join(ROOT, "state", "research_auto"))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--universe-file", default=None)
    ap.add_argument("--budget", type=int, default=TOTAL_TRIAL_BUDGET)
    ap.add_argument("--nightly-trials", type=int, default=NIGHTLY_RANDOM_TRIALS)
    a = ap.parse_args(argv)
    if not (1 <= a.budget <= TOTAL_TRIAL_BUDGET and 0 <= a.nightly_trials <= NIGHTLY_RANDOM_TRIALS):
        ap.error(f"--budget must be 1..{TOTAL_TRIAL_BUDGET} and --nightly-trials 0..{NIGHTLY_RANDOM_TRIALS}")
    now = now or datetime.now(timezone.utc)
    env = dict(os.environ if environ is None else environ)
    removed = strip_credentials(env)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    state = os.path.abspath(a.state_dir)
    task_dir = os.path.join(state, "task")
    os.makedirs(os.path.join(task_dir, "logs"), exist_ok=True)
    stamp, key = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y-%m-%d")
    base = list(child_command) if child_command else [sys.executable, "-B", MODULE]
    base += ["--state-dir", state, "--device", a.device] + (["--data-dir", a.data_dir] if a.data_dir else [])
    universe = os.path.abspath(a.universe_file) if a.universe_file else None
    base += ["--universe-file", universe] if universe else []
    before = registered_trials(state)
    ask = trials_to_request(before, a.nightly_trials, a.budget)
    entry = {"started_utc": now.isoformat(), "cycle": key, "pid": os.getpid(), "trials_before": before,
             "random_trials_requested": ask, "budget": a.budget, "universe_file": universe,
             "budget_spent": before >= a.budget, "credential_variables_removed": len(removed)}
    code, doc, secs = _child(base + ["run-cycle", "--cycle-key", key, "--random-trials", str(ask)], CYCLE_TIMEOUT_S,
                             env, os.path.join(task_dir, "logs", f"{stamp}_cycle.txt"))
    entry.update(cycle_exit=code, cycle_seconds=secs, cycle_status=(doc or {}).get("status"),
                 trials_total=(doc or {}).get("trials_total"), registered=(doc or {}).get("registered_this_cycle"),
                 survivors=(doc or {}).get("survivors"), passed_dev_gate=(doc or {}).get("passed_dev_gate"))
    locked = code == 15 and "lock" in str((doc or {}).get("reason", ""))
    problems = []
    if code != 0 or doc is None or doc.get("status") not in ("CYCLE_COMPLETE", "ALREADY_REPORTED"):
        problems.append("another run holds the lock" if locked else
                        f"cycle failed (exit {code}): {(doc or {}).get('reason') or 'see the log'}")
    elif now.weekday() == VERIFY_WEEKDAY:
        vcode, vdoc, vsecs = _child(base + ["verify"], VERIFY_TIMEOUT_S, env,
                                    os.path.join(task_dir, "logs", f"{stamp}_verify.txt"))
        entry.update(verify_exit=vcode, verify_seconds=vsecs, verify_ok=(vdoc or {}).get("ok"),
                     verify_recomputed=(vdoc or {}).get("recomputed"))
        if vcode != 0 or not (vdoc or {}).get("ok"):
            problems.append(f"weekly verify failed (exit {vcode}): {(vdoc or {}).get('problems') or 'see the log'}")
    level = "FAILED" if problems and not locked else "LOCKED" if locked else \
        "SURVIVOR" if entry.get("survivors") else "OK"
    entry.update(level=level, problems=problems, finished_utc=datetime.now(timezone.utc).isoformat())
    with open(os.path.join(task_dir, "task_journal.jsonl"), "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    if level != "LOCKED":                                   # a refused second instance does not overwrite the health
        _write_json(os.path.join(task_dir, "HEALTH_LATEST.json"), {
            **entry, "meaning": {"OK": "cycle ran; no candidate", "FAILED": "the run or its verification failed",
                                 "SURVIVOR": "a trial passed every gate: a candidate for frozen forward shadow "
                                             "tracking, for a person to review. Not evidence of profit."}[level]})
    print(json.dumps(entry, indent=1, sort_keys=True))
    return {"OK": EXIT_OK, "LOCKED": EXIT_LOCKED, "FAILED": EXIT_FAILED, "SURVIVOR": EXIT_SURVIVOR}[level]


if __name__ == "__main__":
    sys.exit(run())
