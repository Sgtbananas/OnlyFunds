"""Cycle report stub (JSON and Markdown).

Each completed cycle writes ``reports/cycle_<cycle id>.json`` and ``.md`` once (never overwritten), and
``reports/LATEST.json`` atomically. RL0 jobs are no-ops, so the report only describes what the orchestrator did.
It makes no research claim: there is no data, hypothesis, model, experiment, strategy or recommendation yet.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from typing import Any, Dict

from core.research_engine.jobs import atomic_write_json, canonical, write_once_bytes

REPORTS_DIR = "reports"
SCOPE_STATEMENT = ("RL0 orchestrator skeleton: every job is a no-op. No market data, hypothesis, model, experiment "
                   "or strategy was processed, nothing was validated or promoted, and no trading, paper or live "
                   "account was touched.")
# Used when the store holds jobs other than NOOP (for example RL4a's synthetic training jobs), so the no-op
# statement above is never shown for work that was not a no-op.
HANDLER_SCOPE = ("Research engine cycle: jobs were run by registered research-only handlers (kinds: {kinds}). "
                 "This orchestrator report records job states only; each handler's own outputs hold its results. "
                 "Nothing was promoted, and no trading, paper or live account was touched.")


def scope_for(jobs: Dict[str, Dict[str, Any]]) -> str:
    kinds = sorted({j["kind"] for j in jobs.values()})
    if set(kinds) <= {"NOOP"}:
        return SCOPE_STATEMENT
    return HANDLER_SCOPE.format(kinds=", ".join(kinds))


def build(summary: Dict[str, Any], jobs: Dict[str, Dict[str, Any]], budgets: Dict[str, Any]) -> Dict[str, Any]:
    states = Counter(j["state"] for j in jobs.values())
    return {"schema": 1, "kind": "research_cycle_report", "scope": scope_for(jobs), "cycle": summary,
            "budgets": budgets, "job_states": dict(sorted(states.items())), "jobs_total": len(jobs)}


def markdown(rep: Dict[str, Any]) -> str:
    c, b = rep["cycle"], rep["budgets"]
    lines = [f"# Research cycle {c['cycle_id']}", "", f"**Scope:** {rep['scope']}", "",
             "| Item | Value |", "|---|---|",
             f"| Status | {c['status']} |", f"| Started / ended (UTC) | {c['started_at']} / {c['ended_at']} |",
             f"| Jobs submitted (new) | {c['submitted_new']} |", f"| Jobs claimed | {c['claimed']} |",
             f"| Succeeded / resumed | {c['succeeded']} / {c['resumed']} |",
             f"| Failed (will retry / final) | {c['failed_retry']} / {c['failed_final']} |",
             f"| Interrupted jobs recovered at start | {len(c['recovered'])} |",
             f"| Stop reason | {c['stop_reason'] or 'none (no pending jobs)'} |", "",
             "## Budgets", "", f"Defaults are {b['limits']['status']}.", "",
             "| Budget | Limit | Used |", "|---|---|---|",
             f"| Jobs per cycle | {b['limits']['max_jobs_per_cycle']} | {b['usage']['jobs_claimed']} |",
             f"| Wall time (s) | {b['limits']['max_wall_seconds']} | {b['usage']['wall_seconds']} |",
             f"| Storage (bytes) | {b['limits']['max_disk_bytes']} | {b['usage']['disk_bytes']} |",
             f"| Workers | {b['limits']['max_workers']} | {b['usage']['workers']} |", "",
             "## Job states (all cycles)", "", "| State | Jobs |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rep["job_states"].items()] or ["| (none) | 0 |"]
    return "\n".join(lines) + "\n"


def write(root: str, rep: Dict[str, Any]) -> str:
    d = os.path.join(root, REPORTS_DIR)
    os.makedirs(d, exist_ok=True)
    cid = rep["cycle"]["cycle_id"]
    path = os.path.join(d, f"cycle_{cid}.json")
    write_once_bytes(path, (json.dumps(json.loads(canonical(rep)), indent=1, sort_keys=True) + "\n").encode())
    write_once_bytes(os.path.join(d, f"cycle_{cid}.md"), markdown(rep).encode("utf-8"))
    atomic_write_json(os.path.join(d, "LATEST.json"), {"cycle_id": cid, "report": os.path.basename(path),
                                                       "status": rep["cycle"]["status"]})
    return path
