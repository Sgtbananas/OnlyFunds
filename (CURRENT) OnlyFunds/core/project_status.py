"""Read-only summaries of the project's research outputs for the app's Research tab.

The shadow tracker, the automated exploration research and the forward paper deployment write their results under
the state folder; the app did not show any of it. Nothing here writes, trades or uses the network. A missing file is
reported as None (the caller says so on screen); an unreadable or malformed file raises ProjectStatusError naming the
file and the exact problem.
"""
from __future__ import annotations

from datetime import datetime, timezone
import glob
import json
import os
import re


class ProjectStatusError(ValueError):
    pass


def _read(path: str) -> str | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise ProjectStatusError(f"project_status._read: {path}: unreadable: {type(exc).__name__}: {exc}") from exc


def _modified(path: str) -> str:
    return datetime.fromtimestamp(os.path.getmtime(path), timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _bullets(text: str, heading: str) -> list[str]:
    """The '- ' lines under a '## heading' section, up to the next heading."""
    match = re.search(rf"^## {re.escape(heading)}\s*$(.*?)(?=^#|\Z)", text, re.M | re.S)
    if not match:
        return []
    return [line[2:].strip() for line in match.group(1).splitlines() if line.startswith("- ")]


def shadow_health(state_dir: str) -> dict | None:
    """{status, checked, open_issues, text, path, modified} from shadow/HEALTH_LATEST.md."""
    path = os.path.join(state_dir, "shadow", "HEALTH_LATEST.md")
    text = _read(path)
    if text is None:
        return None
    status = re.search(r"^# OF2 shadow health: (.+)$", text, re.M)
    checked = re.search(r"^Checked (\S+)", text, re.M)
    if not status or not checked:
        raise ProjectStatusError(f"project_status.shadow_health: {path}: missing the '# OF2 shadow health:' title or "
                                 "the 'Checked' line")
    issues = [i for i in _bullets(text, "Open issues") if i.lower() != "none"]
    return {"status": status.group(1).strip(), "checked": checked.group(1).rstrip(";"), "open_issues": issues,
            "text": text, "path": path, "modified": _modified(path)}


def shadow_report(state_dir: str) -> dict | None:
    """{run, evaluated_through, text, path, modified} from shadow/SHADOW_REPORT_LATEST.md."""
    path = os.path.join(state_dir, "shadow", "SHADOW_REPORT_LATEST.md")
    text = _read(path)
    if text is None:
        return None
    run = re.search(r"^- Run: `([^`]+)`; evaluated through UTC day \*\*([0-9-]+)\*\*", text, re.M)
    if not run:
        raise ProjectStatusError(f"project_status.shadow_report: {path}: missing the '- Run: `...`; evaluated through "
                                 "UTC day **...**' line")
    return {"run": run.group(1), "evaluated_through": run.group(2), "text": text, "path": path,
            "modified": _modified(path)}


def latest_research_cycle(state_dir: str) -> dict | None:
    """{cycle, trials, passed_dev, survivors, text, path, modified} from the newest research_auto cycle report."""
    reports = sorted(glob.glob(os.path.join(state_dir, "research_auto", "reports", "cycle_*.md")))
    if not reports:
        return None
    path = reports[-1]
    text = _read(path)
    fields = {}
    for key, pattern in (("trials", r"^- Trials counted so far: (\d+)"), ("passed_dev", r"^- Passed the DEV gate: (\d+)"),
                         ("survivors", r"^- Survivors[^:]*: (\d+)")):
        found = re.search(pattern, text, re.M)
        if not found:
            raise ProjectStatusError(f"project_status.latest_research_cycle: {path}: no line matching {pattern!r}")
        fields[key] = int(found.group(1))
    cycle = os.path.basename(path)[len("cycle_"):-len(".md")]
    return dict(fields, cycle=cycle, text=text, path=path, modified=_modified(path))


def research_progress(state_dir: str, recent: int = 7) -> dict | None:
    """Is the automated research getting closer to a strategy worth tracking? One row per cycle report:
    trials so far, best deflated Sharpe (DSR) and the DEV bar it must reach, gate passers and survivors; plus a plain
    verdict comparing the best DSR of the last `recent` cycles with the best before them.

    Reports older than the gate fields (the first cycle) are kept with bar None. A report that is not JSON or lacks
    its table or trial count raises ProjectStatusError."""
    paths = sorted(glob.glob(os.path.join(state_dir, "research_auto", "reports", "cycle_*.json")))
    if not paths:
        return None
    rows = []
    for path in paths:
        try:
            data = json.loads(_read(path))
            table = data["table"]
            scored_trials = [r for r in table if r["dsr"] is not None]     # no DSR: trial not scorable (shown)
            best = max(scored_trials, key=lambda r: float(r["dsr"])) if scored_trials else None
            gates = data.get("gates_in_force") or {}
            rows.append({"cycle": str(data["cycle"]), "trials": int(data["trials_total"]),
                         "best DSR": round(float(best["dsr"]), 3) if best else None,
                         "best trial": str(best.get("trial_id", "?")) if best else None,
                         "DSR bar": gates.get("dev_deflated_sharpe_min"),
                         "passed DEV gate": len(data.get("passed_dev_gate", [])),
                         "survivors": len(data.get("survivors", [])),
                         "trials without a DSR": len(table) - len(scored_trials)})
        except (ValueError, TypeError, KeyError) as exc:
            raise ProjectStatusError(f"project_status.research_progress: {path}: malformed cycle report: "
                                     f"{type(exc).__name__}: {exc}") from exc
    rows.sort(key=lambda r: (r["trials"], r["cycle"]))
    scored = [r for r in rows if r["best DSR"] is not None]
    latest = scored[-1] if scored else rows[-1]
    bar = latest["DSR bar"]
    if not scored or bar is None:
        return {"rows": rows, "verdict": "not enough scored cycles to judge", "direction": "unknown"}
    best_now = max(r["best DSR"] for r in scored[-recent:])
    before = [r["best DSR"] for r in scored[:-recent]]
    leader = max(scored, key=lambda r: r["best DSR"])
    first_lead = next(r["cycle"] for r in scored if r["best trial"] == latest["best trial"])
    if latest["survivors"]:
        direction = "survivor"
        verdict = f"{latest['survivors']} survivor(s) in the latest cycle: candidates for forward shadow tracking."
    elif before and best_now > max(before) + 0.01:
        direction = "improving"
        verdict = (f"Improving: the best DSR in the last {recent} cycles ({best_now:.2f}) beats everything before "
                   f"({max(before):.2f}); the bar is {bar:.2f}.")
    else:
        direction = "flat"
        verdict = (f"Not improving: the best DSR is {latest['best DSR']:.2f} against a bar of {bar:.2f} "
                   f"({latest['best DSR'] / bar:.0%} of the way). The best ever was {leader['best DSR']:.2f} "
                   f"({leader['best trial']}, cycle {leader['cycle']}); the current leader {latest['best trial']} has "
                   f"led since cycle {first_lead}. More trials of the same kind are not closing the gap.")
    return {"rows": rows, "verdict": verdict, "direction": direction}


def shortlist_benchmark(state_dir: str) -> dict | None:
    """{generated, usdt_apy, rows, passed_usdt, passed_both, text, path, modified} from
    research_shortlist/SHORTLIST_LATEST.json (written by research/benchmark_shortlist.py)."""
    path = os.path.join(state_dir, "research_shortlist", "SHORTLIST_LATEST.json")
    raw = _read(path)
    if raw is None:
        return None
    try:
        data = json.loads(raw)
        rows = []
        for r in data["results"]:
            dev, val = r["windows"]["DEV"], r["windows"]["VAL"]
            rows.append({"trial": r["trial_id"], "family": r["spec"]["family"],
                         "in coins %": round(float(r["avg_exposure_pct"]), 1),
                         "DEV ROI % (USDT)": round(float(dev["strategy"]["roi_pct"]), 1),
                         "VAL ROI % (USDT)": round(float(val["strategy"]["roi_pct"]), 1),
                         "holdout ROI %": round(float(r["holdout_return_pct"]), 1),
                         "VAL max DD %": round(float(val["strategy"]["max_dd_pct"]), 1),
                         "BTC VAL ROI %": round(float(val["btc"]["roi_pct"]), 1),
                         "BTC VAL max DD %": round(float(val["btc"]["max_dd_pct"]), 1),
                         "BTC same exposure VAL ROI %": round(float(val["btc_same_exposure"]["roi_pct"]), 1),
                         "beats USDT": bool(r["beats_usdt"]), "verdict": str(r["verdict"])})
        out = {"generated": str(data["generated"]), "usdt_apy": float(data["usdt_apy"]), "rows": rows,
               "passed_usdt": int(data["passed_usdt"]), "passed_both": int(data["passed_both"])}
    except (ValueError, TypeError, KeyError) as exc:
        raise ProjectStatusError(f"project_status.shortlist_benchmark: {path}: malformed report: "
                                 f"{type(exc).__name__}: {exc}") from exc
    try:
        out["chart"], out["chart_error"] = shortlist_chart_rows(data["results"], path), None
    except ProjectStatusError as exc:
        out["chart"], out["chart_error"] = [], str(exc)
    md = os.path.join(os.path.dirname(path), "SHORTLIST_LATEST.md")
    return dict(out, text=_read(md) or "", path=path, modified=_modified(path))


SHORTLIST_SERIES = ("trial", "USDT", "BTC buy-and-hold")


def shortlist_chart_rows(results: list, path: str) -> list[dict]:
    """Long-form bars {trial, window, series, ROI %} for the shortlist chart: per trial, its own ROI, USDT held and
    BTC buy-and-hold in DEV and VAL, and its own ROI and USDT on the holdout coins (the report has no BTC figure
    there). Raises ProjectStatusError naming the file, the trial and the missing or non-numeric figure."""
    if not isinstance(results, list) or not results:
        raise ProjectStatusError(f"project_status.shortlist_chart_rows: {path}: 'results' must be a non-empty list, "
                                 f"got {type(results).__name__}")
    rows = []
    for i, r in enumerate(results):
        trial = r.get("trial_id") if isinstance(r, dict) else None
        label = trial if isinstance(trial, str) and trial else f"result #{i}"

        def figure(*keys):
            node = r
            for key in keys:
                if not isinstance(node, dict) or key not in node:
                    raise ProjectStatusError(f"project_status.shortlist_chart_rows: {path}: {label}: missing "
                                             f"{'.'.join(keys)}")
                node = node[key]
            if isinstance(node, bool) or not isinstance(node, (int, float)) or node != node:
                raise ProjectStatusError(f"project_status.shortlist_chart_rows: {path}: {label}: "
                                         f"{'.'.join(keys)} is not a number: {node!r}")
            return round(float(node), 1)

        if label != trial:
            raise ProjectStatusError(f"project_status.shortlist_chart_rows: {path}: {label}: missing trial_id")
        for window in ("DEV", "VAL"):
            for series, key in zip(SHORTLIST_SERIES, ("strategy", "usdt", "btc")):
                rows.append({"trial": trial, "window": window, "series": series,
                             "ROI %": figure("windows", window, key, "roi_pct")})
        rows.append({"trial": trial, "window": "holdout", "series": "trial",
                     "ROI %": figure("holdout_return_pct")})
        rows.append({"trial": trial, "window": "holdout", "series": "USDT",
                     "ROI %": figure("usdt_full_period_pct")})
    return rows


def forward_deployments(state_dir: str) -> list[dict]:
    """One row per forward paper deployment ledger: cash, open positions, trades, decisions, last bar, last update."""
    rows = []
    for path in sorted(glob.glob(os.path.join(state_dir, "forward_deployments", "*", "paper", "paper_ledger.json"))):
        name = path.split(os.sep)[-3]
        try:
            data = json.loads(_read(path))
            row = {"deployment": name, "initial capital": float(data["initial_capital"]), "cash": float(data["cash"]),
                   "open positions": len(data["positions"]), "closed trades": len(data["trades"]),
                   "decisions": len(data["decisions"]), "failed orders": len(data["failed_orders"]),
                   "last bar": str(data.get("last_bar") or "none"), "last updated": _modified(path)}
        except (ValueError, TypeError, KeyError) as exc:
            raise ProjectStatusError(f"project_status.forward_deployments: {path}: malformed ledger: "
                                     f"{type(exc).__name__}: {exc}") from exc
        rows.append(row)
    return rows
