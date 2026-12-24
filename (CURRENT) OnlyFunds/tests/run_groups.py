"""Test groups and a bounded parallel runner for the OnlyFunds suite (standard library only; no new dependencies).

**Groups** (``tests/test_groups.json``, durations measured on this machine by a full serial run):

- ``fast``: test files whose measured run time is under ``fast_limit_s``. For development loops.
- ``integration:<name>``: a named subsystem group (``research``, ``paper``, ``shadow``, ``engine``) for a finished
  implementation batch.
- ``full``: every ``tests/test_*.py`` file on disk, whether measured or not. The complete regression suite.

**Parallel mode** (``--workers N``, 1 to 4): test files are shared out over N pytest processes, longest measured
first, each to the least-loaded worker. Every assertion is unchanged and every collected test runs exactly once.
Each worker gets:

- its own new temporary folder (``--basetemp``, created fresh, never an existing folder);
- its own JUnit report;
- with ``--guard``, its own network-guard log.

Workers run at below-normal priority so the desktop and the paper bots stay responsive.

**Splitting** (on by default with more than one worker; ``--no-split`` turns it off): a file that alone would take
longer than an even share of the whole run is split into ``k`` shards. Shard ``i`` keeps the file's tests whose
position in collection order is ``i`` modulo ``k``; the others are deselected (this module's
``pytest_collection_modifyitems``, active only in a worker the runner gives an ``OF2_TEST_SHARDS`` setting). Every
test of the file runs exactly once, in the same relative order, but the file's module-scoped fixtures are built once
per shard, and a test no longer runs after the tests of the other shards.

**The combined result** gives exact passed, failed, skipped and error counts, every skip reason and every failing
test. It reports failure if a worker failed, a report is missing, a test failed or errored, a test ran twice or,
with ``--guard``, any worker's guard log is missing (the guard did not load) or not empty (a connection was
attempted).

``compare`` checks two JUnit reports test by test, for example a serial run against a parallel run of the same
code: the same tests, with the same outcomes.

    python tests/run_groups.py list [--group G]
    python tests/run_groups.py run --group fast|full|integration:NAME [--workers N] [--no-split] [--out DIR]
                                    [--guard GUARD_DIR --site SITE_DIR] [-- extra pytest args]
    python tests/run_groups.py compare A.xml B.xml
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
GROUPS_FILE = os.path.join(HERE, "test_groups.json")
MAX_WORKERS = 4
SHARD_ENV = "OF2_TEST_SHARDS"
PLUGIN = "tests.run_groups"          # imported from the worker's working folder (the app folder)
# Numeric libraries (numpy/BLAS, LightGBM, torch, numexpr) each start one thread per core in every
# pytest worker, so 4 workers asked for 4x the machine and pinned it at 100%. Cap each worker's
# share; a value the caller already set is kept.
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS")


def cap_threads(env: Dict[str, str], workers: int) -> Dict[str, str]:
    per = str(max(1, (os.cpu_count() or 2) // (2 * max(1, workers))))
    for name in THREAD_VARS:
        env.setdefault(name, per)
    return env


# ---------------------------------------------------------------------------------------------- groups
def discover(tests_dir: str = HERE) -> List[str]:
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(tests_dir, "test_*.py")))


def load_groups(path: str = GROUPS_FILE) -> Dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def select(group: str, groups: Dict, files: List[str]) -> List[str]:
    """The test files of a group. ``full`` is every file on disk: a new, unmeasured file is never left out."""
    measured = groups["files"]
    if group == "full":
        return list(files)
    if group == "fast":
        return [f for f in files if f in measured and measured[f] < groups["fast_limit_s"]]
    if group.startswith("integration:"):
        name = group.split(":", 1)[1]
        if name not in groups["integration"]:
            raise SystemExit(f"unknown integration group {name!r}; known: {sorted(groups['integration'])}")
        members = set(groups["integration"][name])
        return [f for f in files if f in members]
    raise SystemExit(f"unknown group {group!r}")


def _default(files: List[str], seconds: Dict[str, float]) -> float:
    known = sorted(seconds[f] for f in files if f in seconds)
    return known[len(known) // 2] if known else 1.0


def schedule(files: List[str], seconds: Dict[str, float], workers: int) -> List[List[str]]:
    """Longest-processing-time-first: deterministic, every unit exactly once. Unmeasured units count as the median."""
    default = _default(files, seconds)
    order = sorted(files, key=lambda f: (-seconds.get(f, default), f))
    bins: List[List[str]] = [[] for _ in range(max(1, workers))]
    load = [0.0] * len(bins)
    for f in order:
        i = min(range(len(bins)), key=lambda k: (load[k], k))
        bins[i].append(f)
        load[i] += seconds.get(f, default)
    return [sorted(b) for b in bins if b]


def shard_units(files: List[str], seconds: Dict[str, float], workers: int) -> Tuple[List[str], Dict[str, float]]:
    """Work units: a whole file ``name.py``, or shard ``name.py#i/k`` of a file that alone exceeds an even share."""
    default = _default(files, seconds)
    share = sum(seconds.get(f, default) for f in files) / max(1, workers)
    units: List[str] = []
    secs: Dict[str, float] = {}
    for f in files:
        s = seconds.get(f, default)
        k = min(workers, math.ceil(s / share)) if workers > 1 and share > 0 and s > share else 1
        if k == 1:
            units.append(f)
            secs[f] = s
        else:
            for i in range(k):
                units.append(f"{f}#{i}/{k}")
                secs[f"{f}#{i}/{k}"] = s / k
    return units, secs


def worker_args(chunk: List[str]) -> Tuple[List[str], Dict[str, Dict]]:
    """The files a worker passes to pytest, and its shard setting ({file: {"k": k, "keep": [i, ...]}})."""
    files: List[str] = []
    shards: Dict[str, Dict] = {}
    for u in chunk:
        name, _, part = u.partition("#")
        if name not in files:
            files.append(name)
        if part:
            i, k = (int(x) for x in part.split("/"))
            shards.setdefault(name, {"k": k, "keep": []})["keep"].append(i)
    return files, shards


def pytest_collection_modifyitems(session, config, items):
    """In a worker given ``OF2_TEST_SHARDS``: keep only this worker's shard of each split file."""
    spec = os.environ.get(SHARD_ENV)
    if not spec:
        return
    shards = json.loads(spec)
    position: Dict[str, int] = collections.defaultdict(int)
    keep, drop = [], []
    for item in items:
        name = os.path.basename(str(item.path))
        if name in shards:
            i = position[name]
            position[name] += 1
            (keep if i % shards[name]["k"] in shards[name]["keep"] else drop).append(item)
        else:
            keep.append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


# ---------------------------------------------------------------------------------------------- reports
def read_junit(path: str) -> Dict[str, Dict]:
    """nodeid -> {outcome, message, time}. Outcome is passed, failed, error or skipped."""
    out: Dict[str, Dict] = {}
    root = ET.parse(path).getroot()
    for tc in root.iter("testcase"):
        nodeid = f"{tc.get('classname')}::{tc.get('name')}"
        outcome, msg = "passed", ""
        for tag in ("failure", "error", "skipped"):
            el = tc.find(tag)
            if el is not None:
                outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag]
                msg = (el.get("message") or "")[:300]
                break
        out[nodeid] = {"outcome": outcome, "message": msg, "time": float(tc.get("time") or 0.0)}
    return out


def summarise(results: Dict[str, Dict]) -> Dict:
    counts = {k: 0 for k in ("passed", "failed", "error", "skipped")}
    for r in results.values():
        counts[r["outcome"]] += 1
    return {"tests": len(results), **counts,
            "skips": sorted(f"{n} ({r['message']})" for n, r in results.items() if r["outcome"] == "skipped"),
            "failures": sorted(n for n, r in results.items() if r["outcome"] in ("failed", "error"))}


def compare(a: Dict[str, Dict], b: Dict[str, Dict]) -> Dict:
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    changed = sorted(n for n in set(a) & set(b) if a[n]["outcome"] != b[n]["outcome"])
    return {"same": not (only_a or only_b or changed), "only_in_first": only_a, "only_in_second": only_b,
            "outcome_changed": [(n, a[n]["outcome"], b[n]["outcome"]) for n in changed],
            "tests_compared": len(set(a) & set(b))}


def guard_state(logs: List[str]) -> Tuple[bool, List[str]]:
    problems = []
    for p in logs:
        if not os.path.exists(p):
            problems.append(f"{p}: missing (the network guard did not load in that worker)")
        elif os.path.getsize(p):
            problems.append(f"{p}: not empty (a network connection was attempted and blocked)")
    return not problems, problems


# ---------------------------------------------------------------------------------------------- running
def run(files: List[str], workers: int, out_dir: str, guard: Optional[Tuple[str, str]] = None,
        extra: Optional[List[str]] = None, tests_dir: str = HERE, seconds: Optional[Dict[str, float]] = None,
        cwd: str = APP, split: bool = True) -> Dict:
    if not 1 <= workers <= MAX_WORKERS:
        raise SystemExit(f"--workers must be 1..{MAX_WORKERS}")
    os.makedirs(out_dir, exist_ok=True)
    seconds = dict(seconds or {})
    units, secs = shard_units(files, seconds, workers) if split else (list(files), seconds)
    plan = schedule(units, secs, workers)
    temp_root = tempfile.mkdtemp(prefix="of2_tests_")            # fresh: pytest clears a basetemp it is given
    flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    procs, logs, xmls = [], [], []
    t0 = time.monotonic()
    for i, chunk in enumerate(plan, 1):
        xml = os.path.join(out_dir, f"worker{i}.xml")
        log = os.path.join(out_dir, f"worker{i}_guard.jsonl")
        chunk_files, shards = worker_args(chunk)
        cmd = [sys.executable, "-B", "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
               "--basetemp", os.path.join(temp_root, f"w{i}"), "--junitxml", xml]
        env = cap_threads(dict(os.environ), workers)
        env["OF2_SHARED_FIXTURES"] = os.path.join(temp_root, "shared")      # tests/shared_fixture.py: built once per run
        env.pop(SHARD_ENV, None)
        if shards:
            cmd += ["-p", PLUGIN]
            env[SHARD_ENV] = json.dumps(shards, sort_keys=True)
        if guard:
            cmd += ["-p", "of2_net_guard"]
            env["PYTHONPATH"] = os.pathsep.join(guard)
            env["OF2_NET_GUARD_LOG"] = log
            logs.append(log)
        cmd += list(extra or []) + [os.path.join(tests_dir, f) for f in chunk_files]
        out = open(os.path.join(out_dir, f"worker{i}.txt"), "w", encoding="utf-8")
        procs.append((subprocess.Popen(cmd, cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT,
                                       creationflags=flags), out, chunk))
        xmls.append(xml)
    codes = []
    for p, out, _ in procs:
        codes.append(p.wait())
        out.close()
    wall = time.monotonic() - t0
    results: Dict[str, Dict] = {}
    runs: Dict[str, int] = collections.Counter()
    missing = []
    for x in xmls:
        if os.path.exists(x):
            part = read_junit(x)
            runs.update(part.keys())
            results.update(part)
        else:
            missing.append(x)
    twice = sorted(n for n, c in runs.items() if c > 1)
    s = summarise(results)
    g_ok, g_problems = guard_state(logs) if guard else (None, [])
    ok = not missing and not twice and s["failed"] == 0 and s["error"] == 0 and all(c in (0, 5) for c in codes) \
        and (g_ok is not False) and s["tests"] > 0
    doc = {"ok": ok, "wall_s": round(wall, 1), "workers": len(plan), "worker_exit_codes": codes,
           "files": len(files), "split": sorted({u.partition("#")[0] for u in units if "#" in u}),
           "plan": [{"units": c, "estimated_s": round(sum(secs.get(u, 0) for u in c))} for c in plan],
           "guard_loaded_and_clean": g_ok, "guard_problems": g_problems, "missing_reports": missing,
           "ran_more_than_once": twice, **s}
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="run_groups", description="OnlyFunds test groups and parallel runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("--group", default=None)
    ru = sub.add_parser("run")
    ru.add_argument("--group", required=True)
    ru.add_argument("--workers", type=int, default=1)
    ru.add_argument("--no-split", action="store_true", help="never split a file over workers")
    ru.add_argument("--out", default=None)
    ru.add_argument("--guard", default=None, help="folder holding of2_net_guard.py")
    ru.add_argument("--site", default=None, help="folder whose sitecustomize.py imports the guard")
    ru.add_argument("extra", nargs="*", help="extra pytest arguments (after --)")
    co = sub.add_parser("compare")
    co.add_argument("first")
    co.add_argument("second")
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        doc = compare(read_junit(a.first), read_junit(a.second))
        print(json.dumps(doc, indent=1))
        return 0 if doc["same"] else 1
    groups = load_groups()
    files = discover()
    if a.cmd == "list":
        names = ["fast", "full"] + [f"integration:{n}" for n in sorted(groups["integration"])]
        for g in ([a.group] if a.group else names):
            sel = select(g, groups, files)
            est = sum(groups["files"].get(f, 0) for f in sel)
            print(f"{g}: {len(sel)} files, measured serial time {est / 60:.1f} min")
            if a.group:
                print("\n".join(f"  {f} ({groups['files'].get(f, 'unmeasured')})" for f in sel))
        return 0
    if (a.guard is None) != (a.site is None):
        raise SystemExit("--guard and --site go together")
    out = a.out or tempfile.mkdtemp(prefix="of2_test_run_")
    chosen = select(a.group, groups, files)
    expected = sum(groups["files"].get(f, 0) for f in chosen) / max(1, a.workers)
    from suite_queue import Turn                    # one suite at a time on this machine; quick ones first
    with Turn(f"{a.group} suite ({out})", expected, say=lambda text: print(text, flush=True)):
        doc = run(chosen, a.workers, out, (a.guard, a.site) if a.guard else None, a.extra,
                  seconds=groups["files"], split=not a.no_split)
    print(json.dumps({k: doc[k] for k in doc if k != "plan"}, indent=1))
    print(f"reports: {out}")
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
