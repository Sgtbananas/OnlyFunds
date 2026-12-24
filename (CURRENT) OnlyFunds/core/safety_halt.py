"""Guarded kill-switch clearing, the post-clear entry hold, and an honest "can new entries happen?" status.

The kill switch is a file (``RiskLimits.kill_switch_file``, shared by both paper accounts). The frozen
``RiskManager.clear_kill_switch`` deletes it unconditionally; the app must never call that directly.

Clearing (:func:`clear_kill_switch`) is FAIL-CLOSED: it refuses unless every check is positively satisfied for every
account it is given. Missing, malformed, stale or future evidence never counts as fresh.

1. the typed confirmation phrase is exactly :data:`RESUME_PHRASE`, and the kill-switch reason is readable;
2. every account has a ledger on disk, and every ledger can be locked (no step is running) and reconciles;
3. no account has an open position, a pending exit or a position without a fresh price;
4. every account's last recorded step exists, has a valid timestamp that is recent (``max_data_age_s``) and not in
   the future, and is explicitly marked reliable;
5. every account recorded at least one market price observation recently (valid, recent, not in the future). A
   step's "reliable" flag only says that no open position lacked a price, so it is not evidence of market data;
6. no account is still at or beyond the drawdown limit. The high-water mark is never reset.

A successful clear does NOT resume trading. Before the switch file is removed, a GLOBAL entry hold
(``ENTRY_HOLD.json`` next to the kill-switch file; see ``core.safety_limits``) is written, and every existing account
also gets an ``entry_hold`` record in its ledger. ``PaperTrader`` blocks new entries while either is present, in every
process (the app, ``run_paper.py``) and for every account sharing the kill switch, including accounts created, reset
or recreated after the clear. Entries resume only through :func:`release_entry_hold`, a separate guarded action, which
removes the global hold LAST, so an interrupted release leaves every account blocked.

Post-release policy: once the global hold has been released, accounts created afterwards follow the normal entry rules
(kill switch, approval gate, risk limits, data guards). They are not held.

Every attempt, refused or not, is appended to ``safety_events.jsonl``.
"""
from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

import pandas as pd

from core.paper_trader import INTERVAL_SECONDS, LedgerBusy, PaperTrader, _atomic_write_json, ledger_lock
from core.risk_manager import RiskManager
from core.safety_limits import MAX_OPEN_POSITIONS_CEILING, entry_hold_path, global_entry_hold

RESUME_PHRASE = "RESUME TRADING"
HOLD_RELEASE_PHRASE = "RESUME ENTRIES"
DEFAULT_MAX_DATA_AGE_S = 3600.0
MAX_FUTURE_SKEW_S = 120.0        # a timestamp further ahead than this is a clock problem, not freshness
EVENTS_FILE = "safety_events.jsonl"

DRAWDOWN, MANUAL, UNKNOWN = "DRAWDOWN", "MANUAL", "UNKNOWN"


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class HaltState:
    active: bool
    kind: Optional[str]      # DRAWDOWN | MANUAL | UNKNOWN (None when inactive)
    reason: str
    readable: bool = True


@dataclass
class ClearResult:
    cleared: bool                         # True only if the switch file is verifiably gone
    problems: List[str] = field(default_factory=list)
    message: str = ""


def read_halt(risk: RiskManager) -> HaltState:
    """What the kill-switch file says. Its text is written by the frozen ``RiskManager.engage_kill_switch``."""
    path = risk.limits.kill_switch_file
    if not risk.kill_switch_active():
        return HaltState(False, None, "")
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
    except OSError as exc:
        return HaltState(True, UNKNOWN, f"kill switch active; reason unreadable ({exc})", readable=False)
    low = text.lower()
    kind = DRAWDOWN if low.startswith("max drawdown") else MANUAL if "manual emergency stop" in low else UNKNOWN
    return HaltState(True, kind, text or "no reason recorded")


def _parse_time(value) -> Optional[datetime]:
    """A timezone-aware UTC datetime, or None for anything missing, malformed or without a timezone."""
    if not isinstance(value, str) or not value:
        return None
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError, OverflowError):
        return None
    if ts is pd.NaT or ts.tzinfo is None:
        return None
    return ts.tz_convert("UTC").to_pydatetime()


def _age_problem(what: str, value, now: datetime, max_age_s: float) -> Optional[str]:
    t = _parse_time(value)
    if t is None:
        return f"{what} timestamp is missing or malformed"
    age = (now - t).total_seconds()
    if age < -MAX_FUTURE_SKEW_S:
        return f"{what} timestamp is {-age / 60:.0f} min in the future (clock problem)"
    if age > max_age_s:
        return f"{what} is {age / 60:.0f} min old (limit {max_age_s / 60:.0f} min)"
    return None


def freshness_problems(mode: str, t: PaperTrader, now: datetime,
                       max_data_age_s: float = DEFAULT_MAX_DATA_AGE_S) -> List[str]:
    """Why this account's evidence of recent, reliable market data is insufficient (empty = sufficient)."""
    led = t.ledger
    out = []
    if not os.path.exists(t.ledger_path):
        return [f"{mode} account: no ledger on disk (never stepped); run one step with fresh market data first"]
    hist = led.get("equity_history") or []
    if not hist:
        return [f"{mode} account: no completed step recorded; run one step with fresh market data first"]
    last = hist[-1] if isinstance(hist[-1], dict) else {}
    problem = _age_problem("last step", last.get("time"), now, max_data_age_s)
    if problem:
        out.append(f"{mode} account: {problem}; run one step with fresh market data first")
    if last.get("reliable") is not True:
        out.append(f"{mode} account: the last step is not marked reliable; run a step with fresh data first")
    interval_s = float(INTERVAL_SECONDS.get(t.settings.interval, 300))
    price_window = max(max_data_age_s, 3 * interval_s)   # a completed candle's close can lag by up to ~2 intervals
    fresh_obs = 0
    for info in (led.get("price_info") or {}).values():
        if not isinstance(info, dict):
            continue
        if (_age_problem("price", info.get("time"), now, price_window) is None
                and _age_problem("price", info.get("recorded"), now, max_data_age_s) is None):
            fresh_obs += 1
    if not fresh_obs:
        out.append(f"{mode} account: no market price was recorded in the last {max_data_age_s / 60:.0f} min "
                   "(missing, malformed, stale or future price timestamps); run one step with fresh market data")
    return out


def _account_problems(mode: str, t: PaperTrader, now: datetime, max_data_age_s: float) -> List[str]:
    led = t.ledger
    out = []
    issues = t.reconcile()
    if issues:
        out.append(f"{mode} account: ledger reconciliation failed ({'; '.join(issues)})")
    if led["positions"]:
        out.append(f"{mode} account: {len(led['positions'])} open position(s) ({', '.join(sorted(led['positions']))}); "
                   "clear the kill switch only when no positions remain open")
    if led.get("pending_exits"):
        out.append(f"{mode} account: exit(s) still pending for {', '.join(sorted(led['pending_exits']))}")
    if led.get("unpriced"):
        out.append(f"{mode} account: no fresh price for {', '.join(sorted(led['unpriced']))} (stale market data)")
    out += freshness_problems(mode, t, now, max_data_age_s)
    peak = float(led.get("peak_equity") or 0)
    eq = t.equity(conservative=True)
    if t.risk.drawdown_hit(eq, peak):
        out.append(f"{mode} account: still {100 * (1 - eq / peak):.2f}% below its high-water mark (limit "
                   f"{100 * t.risk.limits.max_drawdown_pct:.0f}%). Trading cannot resume until equity genuinely "
                   "recovers above the limit; the high-water mark is never reset to allow it")
    return out


def _append_event(path: str, record: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _remove_global_hold(path: str) -> None:
    os.remove(path)


def _not_cleared(problems: List[str]) -> ClearResult:
    return ClearResult(False, problems, "Kill switch NOT cleared. Trading remains paused.")


def clear_kill_switch(phrase: str, traders: Dict[str, PaperTrader], risk: RiskManager, events_path: str,
                      now_fn: Callable[[], datetime] = _now,
                      max_data_age_s: float = DEFAULT_MAX_DATA_AGE_S) -> ClearResult:
    """Clear the kill switch only if every check in the module docstring passes. Never raises for a refusal.

    Order (fail-safe): lock every ledger, re-read, check; write the entry hold into every ledger; log; remove the switch
    file; verify it is gone; record. A failure after the holds are saved leaves new entries blocked."""
    now = now_fn()
    halt = read_halt(risk)
    record = {"time": now.isoformat(), "halt_kind": halt.kind, "halt_reason": halt.reason,
              "accounts": sorted(traders)}
    if not halt.active:
        _append_event(events_path, {**record, "action": "KILL_SWITCH_CLEAR_REFUSED",
                                    "problems": ["the kill switch is not active"]})
        return ClearResult(False, ["the kill switch is not active"], "Nothing to clear.")
    problems = []
    if (phrase or "").strip() != RESUME_PHRASE:
        problems.append(f"confirmation phrase does not match (type exactly: {RESUME_PHRASE})")
    if not halt.readable:
        problems.append("the kill-switch reason cannot be read, so the halt cannot be assessed")
    if not traders:
        problems.append("no paper account could be checked")
    missing = [m for m, t in traders.items() if not os.path.exists(t.ledger_path)]
    try:
        with contextlib.ExitStack() as stack:
            for mode, t in traders.items():
                if mode not in missing:
                    stack.enter_context(ledger_lock(t.ledger_path))
                    t.reload()
                problems += _account_problems(mode, t, now, max_data_age_s)
            if problems:
                _append_event(events_path, {**record, "action": "KILL_SWITCH_CLEAR_REFUSED", "problems": problems})
                return _not_cleared(problems)
            hold = {"since": now.isoformat(), "halt_kind": halt.kind,
                    "reason": "the kill switch was cleared; new entries stay paused until they are resumed "
                              "with the separate guarded action"}
            hold_path = entry_hold_path(risk.limits.kill_switch_file)
            _atomic_write_json(hold_path, hold)  # 1. GLOBAL hold first: covers accounts that do not exist yet
            if not global_entry_hold(risk.limits.kill_switch_file):
                problems = ["the global entry hold could not be recorded; kill switch left engaged"]
                _append_event(events_path, {**record, "action": "KILL_SWITCH_CLEAR_REFUSED", "problems": problems})
                return _not_cleared(problems)
            for t in traders.values():           # 2. per-ledger hold records (audit trail; also enforced)
                t.ledger["entry_hold"] = hold
                t._decide("*", "ENTRY_HOLD", hold["reason"])
                t.save()
            _append_event(events_path, {**record, "action": "KILL_SWITCH_CLEARING", "problems": [],
                                        "global_hold": hold_path})
            risk.clear_kill_switch()             # 3. only then remove the switch
            if risk.kill_switch_active():
                problems = ["the kill-switch file is still present after the clearing attempt"]
                _append_event(events_path, {**record, "action": "KILL_SWITCH_CLEAR_FAILED", "problems": problems})
                return _not_cleared(problems)
            for t in traders.values():
                t._decide("*", "HALT_CLEARED", f"kill switch cleared after all safety checks passed "
                                               f"(halt was {halt.kind}: {halt.reason}); entries on hold")
                t.save()
            _append_event(events_path, {**record, "action": "KILL_SWITCH_CLEARED", "problems": []})
    except LedgerBusy as exc:
        problems = [f"a paper ledger is busy ({exc}); try again when no step is running"]
        _append_event(events_path, {**record, "action": "KILL_SWITCH_CLEAR_REFUSED", "problems": problems})
        return _not_cleared(problems)
    return ClearResult(True, [], "Kill switch cleared. Trading has NOT resumed: new entries stay on hold in every "
                                 "account until you resume them with the separate guarded action. Auto-run is off.")


def release_entry_hold(phrase: str, traders: Dict[str, PaperTrader], risk: RiskManager, events_path: str,
                       now_fn: Callable[[], datetime] = _now,
                       max_data_age_s: float = DEFAULT_MAX_DATA_AGE_S) -> ClearResult:
    """Lift the post-clear entry hold, only if the kill switch is off and every account check passes again."""
    now = now_fn()
    record = {"time": now.isoformat(), "accounts": sorted(traders)}
    problems = []
    if (phrase or "").strip() != HOLD_RELEASE_PHRASE:
        problems.append(f"confirmation phrase does not match (type exactly: {HOLD_RELEASE_PHRASE})")
    if risk.kill_switch_active():
        problems.append("the kill switch is active; clear it first")
    if not traders:
        problems.append("no paper account could be checked")
    hold_path = entry_hold_path(risk.limits.kill_switch_file)
    missing = [m for m, t in traders.items() if not os.path.exists(t.ledger_path)]
    try:
        with contextlib.ExitStack() as stack:
            for mode, t in traders.items():
                if mode not in missing:
                    stack.enter_context(ledger_lock(t.ledger_path))
                    t.reload()
                problems += _account_problems(mode, t, now, max_data_age_s)
            if not global_entry_hold(risk.limits.kill_switch_file) and \
                    not any(t.ledger.get("entry_hold") for t in traders.values()):
                problems.append("no entry hold is active")
            if problems:
                _append_event(events_path, {**record, "action": "ENTRY_HOLD_RELEASE_REFUSED", "problems": problems})
                return ClearResult(False, problems, "Entries NOT resumed. New entries remain on hold.")
            for t in traders.values():           # 1. per-ledger records first: the global hold still blocks
                if t.ledger.pop("entry_hold", None) is not None:
                    t._decide("*", "ENTRY_HOLD_RELEASED", "new entries resumed after all safety checks passed")
                    t.save()
            _append_event(events_path, {**record, "action": "ENTRY_HOLD_RELEASING", "problems": []})
            if hold_path and os.path.lexists(hold_path):
                _remove_global_hold(hold_path)   # 2. the global hold LAST: an interruption leaves every account held
            if global_entry_hold(risk.limits.kill_switch_file):
                problems = ["the global entry hold is still present after the release attempt"]
                _append_event(events_path, {**record, "action": "ENTRY_HOLD_RELEASE_FAILED", "problems": problems})
                return ClearResult(False, problems, "Entries NOT resumed. New entries remain on hold.")
            _append_event(events_path, {**record, "action": "ENTRY_HOLD_RELEASED", "problems": []})
    except LedgerBusy as exc:
        problems = [f"a paper ledger is busy ({exc}); try again when no step is running"]
        _append_event(events_path, {**record, "action": "ENTRY_HOLD_RELEASE_REFUSED", "problems": problems})
        return ClearResult(False, problems, "Entries NOT resumed. New entries remain on hold.")
    return ClearResult(True, [], "Entry hold lifted. New entries are possible again only when a step runs and every "
                                 "other check (signal, approval, risk limits) passes.")


def entry_status(trader: PaperTrader, approved_strategies: Optional[int] = None) -> List[str]:
    """Why this account could not open a new position right now (empty list = no account-level block).

    Read-only; it re-evaluates the same account-level conditions the entry path checks, as of the ledger's last
    step. An empty list does not mean a trade will happen: entries still need a signal and the per-trade checks."""
    led = trader.ledger
    out = []
    if trader.risk.kill_switch_active():
        out.append("kill switch active")
    if trader._hold_block():   # global hold or this ledger's record: the same check the entry path uses
        out.append("entries on hold after the kill switch was cleared (resume them with the guarded action)")
    issues = trader.reconcile()
    if issues:
        out.append("ledger reconciliation failed")
    if led.get("unpriced"):
        out.append("open position(s) without a fresh price")
    peak = float(led.get("peak_equity") or 0)
    if trader.risk.drawdown_hit(trader.equity(conservative=True), peak):
        out.append(f"drawdown limit ({100 * trader.risk.limits.max_drawdown_pct:.0f}%) reached")
    if trader.risk.daily_loss_hit(trader.equity(), float(led.get("day_start_equity") or 0)):
        out.append(f"daily loss limit ({100 * trader.risk.limits.max_daily_loss_pct:.0f}%) reached")
    limit = min(trader.settings.risk.max_open_positions, MAX_OPEN_POSITIONS_CEILING)
    if len(led["positions"]) >= limit:
        out.append(f"open-position limit reached ({len(led['positions'])}/{limit})")
    if trader.settings.mode == "approved" and approved_strategies == 0:
        out.append("no strategy has passed validation (approved account takes no new entries)")
    return out
