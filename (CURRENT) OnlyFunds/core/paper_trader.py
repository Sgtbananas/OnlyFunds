"""Paper trading engine.

Uses real CoinEx market data and the same signal engine, exit rules and risk
manager as the backtester. Orders go to ``PaperExecutor`` only; this module
has no code path to a real exchange order.

Each ``step()``:
1. Manages every open position first, whether or not its pair is still in the
   selected list: replays every new completed bar that opened after the entry
   through the stop / trailing / take-profit rules, then checks the latest
   price, then the signal exit. If candles are unavailable, or any of them is
   unfinished, in the future or has unusable times, the stop and take-profit
   are still checked against a live price.
2. Flags any open position that has no fresh price this step (UNPRICED). While
   one exists, no new entries are taken anywhere, and the drawdown check values
   that position at no more than its stop.
3. For a flat selected pair, decides once per new completed bar whether to
   enter (signal + confirmation, approval gate, ML gate if enabled, rotation,
   risk limits). A new entry needs a fresh price.
4. Persists the ledger atomically and records every decision.

Paper modes (``core.strategy_approval``): ``approved`` (default) takes entries
only from strategies approved by validation; ``experimental`` takes entries
from unapproved strategies in a separate, labelled ledger. A ledger never
changes mode.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from core.coinex_client import INTERVAL_SECONDS, candle_interval_ms  # noqa: F401 (core.safety_halt imports INTERVAL_SECONDS from here)
from core.core_signals import generate_signals
from core.data_quality import missing_candles
from core.meta_learner import StrategyRotation
from core.positions import ExitRules, Position, close_trade_record, check_exit, planned_risk
from core.risk_manager import RiskLimits, RiskManager
from core.safety_limits import MAX_OPEN_POSITIONS_CEILING, global_entry_hold
from core.strategy_approval import (APPROVED, EXPERIMENTAL, MODES, MLNotApproved, ml_bundle_problem,
                                    ml_bundle_status)
from core.strategy_utils import within_trading_hours
from core.trade_execution import PaperExecutor, new_client_id

logger = logging.getLogger(__name__)

LEDGER_VERSION = 1
MAX_DECISIONS = 3000
MAX_EQUITY_POINTS = 5000
ENTRY_BAR_FULL_RANGE = 0.10   # an entry in the first 10% of a bar is treated as exposed to its whole range
LOCK_STALE_SECONDS = 300


class LedgerBusy(RuntimeError):
    pass


class LedgerCorrupt(RuntimeError):
    """Ledger (and its backup) unreadable. Never silently replaced with a fresh account."""


class LedgerModeMismatch(RuntimeError):
    """The ledger was created in a different paper mode. Approved and experimental results never mix."""


STOP_REASONS = ("stop_loss", "trailing_stop", "emergency_stop")
REQUIRED_KEYS = {"cash": (int, float), "initial_capital": (int, float), "positions": dict, "trades": list}


def pid_alive(pid: int) -> bool:
    """Whether a process id is running (Windows and POSIX). Unknown -> assume alive (safe)."""
    if pid <= 0:
        return False
    try:
        import psutil  # optional
        return psutil.pid_exists(pid)
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _lock_holder_dead(lock: str) -> bool:
    try:
        with open(lock, encoding="utf-8") as f:
            pid = int((f.read() or "0").strip() or 0)
    except (OSError, ValueError):
        return False
    return pid > 0 and pid != os.getpid() and not pid_alive(pid)


def _release_lock(lock: str, attempts: int = 200) -> None:
    """Remove our lock file. On Windows another process may be reading the holder pid at this instant
    (``_lock_holder_dead``), which makes removal fail briefly; retry for ~1 s, then raise."""
    for _ in range(attempts):
        try:
            os.remove(lock)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            time.sleep(0.005)
    try:
        os.remove(lock)
    except FileNotFoundError:
        pass


def _touch(path: str) -> None:
    try:
        os.utime(path, None)
    except OSError:
        pass


class _OSLock:
    """Exclusive, non-blocking OS lock on ``path`` (never deleted). The OS releases it when the holder's handle
    closes, including when the process dies, so ownership never depends on file age or the clock. Per handle:
    two threads of one process exclude each other too (``msvcrt.locking`` on Windows, ``flock`` on POSIX)."""

    def __init__(self, path: str):
        self.path, self.fh = path, None

    def acquire(self) -> bool:
        fh = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        self.fh = fh
        return True

    def release(self) -> None:
        if self.fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        finally:
            self.fh.close()
            self.fh = None


def _marker_pid(lock: str) -> Optional[int]:
    """The pid written in a legacy ``.lock`` marker, 0 when it is empty or unreadable, None when it is absent."""
    try:
        with open(lock, encoding="utf-8") as f:
            text = f.read().strip()
    except FileNotFoundError:
        return None
    except OSError:
        return 0
    try:
        return int(text or 0)
    except ValueError:
        return 0


@contextmanager
def ledger_lock(path: str, stale_after: Optional[float] = None):
    """Cross-process lock so the UI and ``run_paper.py`` never write the ledger at once.

    Ownership is the OS lock on ``<ledger>.oslock``: it cannot be taken from a live holder however slow it is or
    however the clock moves, and it is freed by the OS if the holder crashes. While holding it, the legacy
    ``<ledger>.lock`` marker (written by older versions of this code) is still honoured: a marker naming another
    LIVE process means busy (never removed by age); one naming a dead process is removed; an empty or unreadable
    marker (an old writer that crashed before writing its pid) is removed only when older than ``stale_after``.
    The marker is then rewritten with our pid so older writers stay out, and on exit only OUR marker is removed.
    """
    lock = path + ".lock"
    stale_after = LOCK_STALE_SECONDS if stale_after is None else stale_after
    os.makedirs(os.path.dirname(lock) or ".", exist_ok=True)
    owner = _OSLock(path + ".oslock")
    if not owner.acquire():
        raise LedgerBusy("paper ledger is being updated by another process")
    try:
        pid = _marker_pid(lock)
        if pid is not None:                              # a legacy writer's marker (no new-style holder can exist)
            if pid == 0:
                try:
                    old_enough = time.time() - os.path.getmtime(lock) > stale_after
                except (FileNotFoundError, PermissionError):
                    raise LedgerBusy("paper ledger lock changed hands; try again")
                if not old_enough:
                    raise LedgerBusy("paper ledger is being updated by another process")
            elif pid != os.getpid() and pid_alive(pid):
                raise LedgerBusy("paper ledger is being updated by another process")
            _release_lock(lock)                          # dead (or long-abandoned empty) legacy marker
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError):
            raise LedgerBusy("paper ledger lock was taken by an older writer; try again")
        try:
            os.write(fd, str(os.getpid()).encode())
        finally:
            os.close(fd)
        try:
            yield
        finally:
            if _marker_pid(lock) == os.getpid():         # cleanup removes only the marker we wrote
                _release_lock(lock)
    finally:
        owner.release()


@dataclass
class PaperSettings:
    interval: str = "5m"
    lookback: int = 500
    strategy: str = "auto"
    threshold: float = 0.35
    initial_capital: float = 1000.0
    fee_rate: float = 0.002
    slippage_pct: float = 0.0005
    stop_slippage_pct: float = 0.002
    max_volume_participation: Optional[float] = 0.10
    gap_check_bars: int = 100   # no entries if any candle is missing in this many recent bars
    use_ml: bool = False
    ml_threshold: float = 0.55
    exit_rules: ExitRules = field(default_factory=ExitRules)
    risk: RiskLimits = field(default_factory=RiskLimits)
    signal_params: Dict[str, Any] = field(default_factory=dict)
    indicator_params: Dict[str, Any] = field(default_factory=dict)
    trading_window: Dict[str, Any] = field(default_factory=dict)  # {enabled, start_time, end_time, timezone}
    mode: str = APPROVED   # "approved": validated strategies only; "experimental": separate labelled ledger


def _now() -> datetime:
    return datetime.now(timezone.utc)


def valid_price(x: Any) -> bool:
    """A usable market price: a real, finite number above zero (rejects NaN, +inf, -inf, 0, negatives)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0


PRICE_COLUMNS = ("Open", "High", "Low", "Close")
STALE_CANDLE = "latest candle is stale"
_ISO_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}(:[0-9]{2}(\.[0-9]{1,9})?)?(Z|[+-][0-9]{2}:?[0-9]{2})")


def _atomic_write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    text = json.dumps(data, default=str, separators=(",", ":"))  # C encoder: ~10x faster than indented dump
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())  # the ledger must survive a power cut, not just a crash
    os.replace(tmp, path)


def quarantine_ledger(state_dir: str) -> List[str]:
    """Move an unreadable ledger (and backup) aside so a new one can start. Returns the new paths."""
    moved = []
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    for name in ("paper_ledger.json", "paper_ledger.json.bak"):
        src = os.path.join(state_dir, name)
        if os.path.exists(src):
            dst = f"{src}.corrupt-{stamp}"
            os.replace(src, dst)
            moved.append(dst)
    return moved


def new_ledger(initial_capital: float, mode: str = APPROVED) -> Dict[str, Any]:
    now = _now()
    return {
        "version": LEDGER_VERSION, "created": now.isoformat(), "mode": mode,
        "initial_capital": float(initial_capital),
        "cash": float(initial_capital), "positions": {}, "pending_exits": {}, "trades": [], "decisions": [],
        "failed_orders": [], "equity_history": [], "last_bar": {}, "last_prices": {},
        "pending_entry_quotes": {},  # pair -> candle awaiting a fresh execution price
        "pending_entry_records": {},  # pair -> shadow record for that candle, journalled if the recovery fails
        "price_info": {},   # pair -> {time, source} of the last fresh price
        "unpriced": {},     # open positions without a fresh price at the last step: pair -> {since, reason}
        "day": now.date().isoformat(), "day_start_equity": float(initial_capital),
        "peak_equity": float(initial_capital), "client_ids": [], "rotation": {},
    }


class PaperTrader:
    def __init__(self, settings: PaperSettings, state_dir: str,
                 data_fn: Optional[Callable[[str, str, int], pd.DataFrame]] = None,
                 price_fn: Optional[Callable[[str], float]] = None,
                 executor: Optional[PaperExecutor] = None, ml_bundle: Optional[Dict] = None,
                 now_fn: Callable[[], datetime] = _now, quote_fn: Optional[Callable[[str], Any]] = None,
                 entry_gate: Optional[Callable[[str, pd.Series, pd.DataFrame], Any]] = None,
                 on_rejected: Optional[Callable[[Dict[str, Any]], None]] = None):
        """``quote_fn(pair)`` -> object with ``bid``/``ask`` (raise to signal stale/unavailable): buys fill at
        the ask, sells at the bid. ``entry_gate(pair, last_signal_row, candles)`` -> (allowed, reason).
        ``on_rejected(record)`` is called for every entry signal that was not taken (shadow tracking).

        In approved mode every entry must pass an approval gate: ``entry_gate`` if given (the forward engine
        passes its own evidence gate), otherwise ``core.strategy_approval.ApprovalGate``. In experimental
        mode only ``entry_gate`` (if any) applies.

        ML filter: this constructor is the final check on the ML approval rule, whatever the caller. A malformed
        bundle is refused; in approved mode a bundle that is not independently verified (``ml_bundle_status`` is
        not "validated") raises ``MLNotApproved``. ``settings.use_ml`` is set to whether a usable model is actually in use, and
        ``ml_status`` says which kind ("off", "validated", or "unvalidated" in experimental mode only).
        Callers should obtain the bundle through ``core.strategy_approval.resolve_ml_bundle``."""
        if settings.mode not in MODES:
            raise ValueError(f"unknown paper mode {settings.mode!r}; choose from {MODES}")
        ml_state = ml_bundle_status(ml_bundle)
        if ml_state == "invalid":
            raise ValueError(f"ml_bundle is not a usable ML filter: {ml_bundle_problem(ml_bundle)}")
        if ml_state == "unvalidated" and settings.mode == APPROVED:
            raise MLNotApproved("the ML filter is not independently verified; it cannot gate the approved "
                                "paper account")
        settings.use_ml = bool(settings.use_ml and ml_bundle is not None)
        self.ml_status = ml_state if settings.use_ml else "off"
        if settings.risk.max_open_positions > MAX_OPEN_POSITIONS_CEILING:
            logger.warning("max_open_positions %s is above the hard ceiling of %s; at most %s positions will be "
                           "opened", settings.risk.max_open_positions, MAX_OPEN_POSITIONS_CEILING,
                           MAX_OPEN_POSITIONS_CEILING)
        self.settings = settings
        if settings.mode == APPROVED and entry_gate is None:
            from core.strategy_approval import ApprovalGate
            entry_gate = ApprovalGate()
        self.quote_fn, self.entry_gate, self.on_rejected = quote_fn, entry_gate, on_rejected
        self.ledger_path = os.path.join(state_dir, "paper_ledger.json")
        if data_fn is None:
            from core.core_data import fetch_klines
            data_fn = fetch_klines
        self.data_fn = data_fn
        self.price_fn = price_fn
        self.executor = executor or PaperExecutor(settings.fee_rate, settings.slippage_pct,
                                                  min_notional=settings.risk.min_notional)
        self.risk = RiskManager(settings.risk)
        self.ml_bundle = ml_bundle
        self.now_fn = now_fn
        self.rotation = StrategyRotation()
        self._step_time: Optional[str] = None
        self._price_problem: Dict[str, str] = {}
        self._fresh: set = set()
        self._entry_block = ""
        self._buy_depth: Dict[str, float] = {}   # quoted size at the best ask, when the feed gives it
        self.ledger = self._load()
        self.executor.remember(self.ledger.get("client_ids", []))
        self.rotation.load(self.ledger.get("rotation"))

    # ------------------------------------------------------------ ledger
    @staticmethod
    def _read_ledger(path: str) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            led = json.load(f)
        if not isinstance(led, dict):
            raise ValueError("ledger is not an object")
        for key, typ in REQUIRED_KEYS.items():
            if not isinstance(led.get(key), typ):
                raise ValueError(f"ledger field {key!r} missing or wrong type")
        for pair, d in led["positions"].items():
            Position.from_dict(d)
        return led

    def _load(self) -> Dict[str, Any]:
        """Load the ledger, falling back to the last good backup. Never silently starts over."""
        bak = self.ledger_path + ".bak"
        errors = []
        for path in (self.ledger_path, bak):
            if not os.path.exists(path):
                continue
            try:
                led = self._read_ledger(path)
            except (OSError, ValueError, TypeError) as exc:
                errors.append(f"{os.path.basename(path)}: {exc}")
                continue
            if path == bak:
                logger.error("Paper ledger unreadable (%s); recovered from backup", errors)
            mode = led.get("mode")
            if mode is not None and mode != self.settings.mode:
                raise LedgerModeMismatch(
                    f"paper ledger {self.ledger_path} belongs to the {mode!r} account, not {self.settings.mode!r}; "
                    "approved and experimental results are kept in separate ledgers")
            base = new_ledger(led.get("initial_capital", self.settings.initial_capital), self.settings.mode)
            base.update(led)
            bad = [p for p, v in base.get("last_prices", {}).items() if not valid_price(v)]
            for p in bad:   # e.g. a NaN ticker stored by an older version: never let it reach equity
                base["last_prices"].pop(p)
                base.get("price_info", {}).pop(p, None)
            if bad:
                logger.error("Paper ledger had invalid last prices for %s; discarded", bad)
            if mode is None:   # written before paper modes existed; its history was not approval-gated
                base["mode"] = self.settings.mode
                base["pre_gate_history"] = bool(led.get("trades") or led.get("positions"))
            return base
        if errors:
            raise LedgerCorrupt("paper ledger and backup are unreadable: " + "; ".join(errors)
                                + ". Inspect or move the file, or use quarantine_ledger() to start a new one.")
        return new_ledger(self.settings.initial_capital, self.settings.mode)

    def _archive_overflow(self, key: str, keep: int) -> None:
        """Move the oldest records beyond ``keep`` to an append-only archive (evidence is never deleted)."""
        rows = self.ledger.get(key, [])
        if len(rows) <= keep:
            return
        overflow, self.ledger[key] = rows[:-keep], rows[-keep:]
        path = os.path.join(os.path.dirname(self.ledger_path), "archive", f"{key}.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        offsets = self.ledger.setdefault("archive_offsets", {})
        committed = offsets.get(key)
        if committed is not None and os.path.exists(path) and os.path.getsize(path) > committed:
            # A crash after the last append and before the ledger save: those rows are still in this ledger.
            with open(path, "r+b") as f:
                f.truncate(committed)
        if key == "equity_history":
            self._fold_archived_equity(path, overflow)
        with open(path, "a", encoding="utf-8") as f:
            for r in overflow:
                f.write(json.dumps(r, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        offsets[key] = os.path.getsize(path)
        self.ledger.setdefault("archived_counts", {})
        self.ledger["archived_counts"][key] = self.ledger["archived_counts"].get(key, 0) + len(overflow)

    def _fold_archived_equity(self, path: str, overflow: List[Dict[str, Any]]) -> None:
        """Keep the peak and worst drawdown of archived equity, so metrics never forget an old drawdown."""
        stats = self.ledger.get("archived_equity")
        rows = list(overflow)
        if stats is None:
            stats = {"peak": None, "max_drawdown_pct": 0.0}
            if os.path.exists(path):     # a ledger archived before these statistics existed
                with open(path, encoding="utf-8") as f:
                    rows = [json.loads(line) for line in f if line.strip()] + rows
        for row in rows:
            value = row.get("equity")
            if not valid_price(value):
                continue
            stats["peak"] = max(float(value), stats["peak"] or 0.0)
            stats["max_drawdown_pct"] = max(stats["max_drawdown_pct"],
                                            (stats["peak"] - float(value)) / stats["peak"] * 100)
        self.ledger["archived_equity"] = stats

    def save(self) -> None:
        led = self.ledger
        self._archive_overflow("decisions", MAX_DECISIONS)
        self._archive_overflow("equity_history", MAX_EQUITY_POINTS)
        led["client_ids"] = led["client_ids"][-5000:]
        led["rotation"] = self.rotation.to_dict()
        if os.path.exists(self.ledger_path):
            os.replace(self.ledger_path, self.ledger_path + ".bak")  # keep the last good copy
        _atomic_write_json(self.ledger_path, led)

    def reset(self, initial_capital: Optional[float] = None) -> None:
        with ledger_lock(self.ledger_path):
            try:                                   # a reset must never lift a post-kill-switch entry hold
                hold = self._load().get("entry_hold") or self.ledger.get("entry_hold")
            except LedgerCorrupt:
                hold = self.ledger.get("entry_hold")
            archive = os.path.join(os.path.dirname(self.ledger_path), "archive")
            if os.path.isdir(archive):             # kept as evidence, but never folded into the new account
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                os.replace(archive, f"{archive}_reset_{stamp}")
            self.ledger = new_ledger(initial_capital or self.settings.initial_capital, self.settings.mode)
            if hold:
                self.ledger["entry_hold"] = hold
            self.rotation = StrategyRotation()
            self.save()

    # ----------------------------------------------------------- helpers
    @property
    def positions(self) -> Dict[str, Position]:
        return {p: Position.from_dict(d) for p, d in self.ledger["positions"].items()}

    def _store_position(self, pos: Position) -> None:
        self.ledger["positions"][pos.pair] = pos.to_dict()

    def equity(self, prices: Optional[Dict[str, float]] = None, conservative: bool = False) -> float:
        """Cash plus open positions at their last known price (entry price if none is known yet).

        ``conservative``: an open position without a fresh price (``ledger["unpriced"]``) is valued at no
        more than its stop. Used for the drawdown halt, so a frozen price can never hide a loss."""
        prices = prices or self.ledger["last_prices"]
        unpriced = self.ledger.get("unpriced", {}) if conservative else {}
        total = self.ledger["cash"]
        for pair, pos in self.positions.items():
            px = self._mark_price(pair, pos, prices)
            if pair in unpriced:
                px = min(px, pos.effective_stop)
            total += pos.qty * px
        return total

    @staticmethod
    def _mark_price(pair: str, pos: Position, prices: Dict[str, float]) -> float:
        """Last known valid price for an open position; the entry price if there is none (never NaN/inf)."""
        px = prices.get(pair)
        return float(px) if valid_price(px) else float(pos.entry_price)

    def price_age_seconds(self, pair: str) -> Optional[float]:
        """Seconds since the last fresh price was observed in the market, or None when that is unknown.

        For a live ticker or quote that is the time it was fetched; for a candle close it is the candle's
        close time, so an old candle can never look new. None has two meanings: no price was ever recorded
        for the pair (normal, not logged), or a price was recorded but its time (malformed, without a time
        zone, or after the clock) or the clock itself cannot be used (logged as an error). The record is kept
        as it is: never corrected, and never reported as 0 seconds old."""
        info = self.ledger.get("price_info", {})
        if isinstance(info, dict) and pair not in info:
            return None
        entry = info[pair] if isinstance(info, dict) else info
        stamp = source = now = None
        try:
            if isinstance(info, dict) and isinstance(entry, dict):
                stamp, source = entry.get("time"), entry.get("source")
            now = self.now_fn()
            if not isinstance(info, dict) or not isinstance(entry, dict):
                raise ValueError(f"the price record is not a table ({repr(entry)[:60]})")
            if not isinstance(now, datetime) or now is pd.NaT or now.utcoffset() is None:
                raise ValueError("the trader clock is not a time with a time zone")
            if isinstance(stamp, str):
                if not _ISO_TIME.fullmatch(stamp):
                    raise ValueError("the price time is not an ISO time with a time zone")
            elif not isinstance(stamp, datetime) or stamp is pd.NaT or stamp.utcoffset() is None:
                raise ValueError("the price time is missing or is not a time with a time zone")
            seen, clock = pd.Timestamp(stamp), pd.Timestamp(now)
            if seen > clock:
                raise ValueError(f"the price time is {(seen - clock).total_seconds()} s after the clock")
            return float((clock - seen).total_seconds())
        except Exception as exc:   # reported as unknown: one bad record must not stop the other pairs' reporting
            logger.error("core.paper_trader.price_age_seconds %s: price age unknown (%s: %s); source %s, recorded time %s, "
                         "clock %s", pair, type(exc).__name__, exc, repr(source)[:60], repr(stamp)[:60], repr(now)[:80])
            return None

    def _mark(self, pair: str, price: float, source: str, observed_at: Optional[str] = None) -> None:
        """Record a fresh price (live quote, ticker, or a candle close that is not stale).

        ``observed_at``: when the price was true in the market. Live prices default to this step's time;
        candle closes pass the candle's close time. ``recorded`` is always this step's processing time."""
        if not valid_price(price):
            raise ValueError(f"refusing to record invalid price {price!r} for {pair}")
        self.ledger["last_prices"][pair] = float(price)
        info = self.ledger.setdefault("price_info", {})
        if isinstance(info, dict):
            info[pair] = {"time": observed_at or self._step_time, "source": source, "recorded": self._step_time}
        else:   # kept as evidence; a damaged record must not stop a fresh price from closing a position
            logger.error("core.paper_trader._mark %s: price_info is not a table (%s); %s price %r used, its time is not "
                         "recorded", pair, repr(info)[:60], source, price)
        self._fresh.add(pair)

    def _candle_close_time(self, last_open_ms: int) -> str:
        step_ms = self._step_ms(self.settings.interval)
        return pd.Timestamp(last_open_ms + step_ms, unit="ms", tz="UTC").isoformat()

    def open_exposure(self) -> float:
        prices = self.ledger["last_prices"]
        return sum(p.qty * float(prices.get(k, p.entry_price)) for k, p in self.positions.items())

    def _decide(self, pair: str, action: str, reason: str, **extra) -> Dict[str, Any]:
        rec = {"time": self.now_fn().isoformat(), "pair": pair, "action": action, "reason": reason,
               "mode": self.settings.mode, **extra}
        self.ledger["decisions"].append(rec)
        logger.info("paper %s %s: %s", pair, action, reason)
        return rec

    def _shadow_missed(self, pair: str, rec: Optional[Dict[str, Any]], reason: str) -> None:
        """Send an entry signal lost to a quote outage to ``on_rejected`` (the docstring promises every entry
        signal not taken reaches it). ``rec`` is the record saved when the outage began."""
        if rec is None:   # only a ledger written before pending records were kept
            logger.warning("paper %s: missed entry signal could not be shadow-recorded (%s; no saved record)",
                           pair, reason)
            return
        if self.on_rejected is not None:
            self.on_rejected({**rec, "action": "DATA_STALE", "reason": reason})

    def _release_unselected_recoveries(self, selected: List[str]) -> None:
        """A pair removed from the selection can never finish its quote recovery: journal the missed signal once."""
        pending, records = self.ledger["pending_entry_quotes"], self.ledger["pending_entry_records"]
        for pair in [p for p in set(pending) | set(records) if p not in selected]:
            pending.pop(pair, None)
            self._shadow_missed(pair, records.pop(pair, None), "entry quote recovery cancelled: pair no longer selected")

    def _roll_day(self) -> None:
        today = self.now_fn().date().isoformat()
        if self.ledger["day"] != today:
            self.ledger["day"] = today
            prices = dict(self.ledger["last_prices"])   # the new day's baseline uses current prices where available
            for pair in self.ledger["positions"]:
                ref, _, _, source, _ = self._live_quote(pair)
                if source is not None:
                    prices[pair] = ref
            self.ledger["day_start_equity"] = self.equity(prices)

    # ------------------------------------------------------------ orders
    def _sell(self, pos: Position, ref_price: float, reason: str) -> Dict[str, Any]:
        if not valid_price(ref_price):   # never execute at NaN/inf/<=0; keep the exit pending instead
            self.ledger["pending_exits"][pos.pair] = reason
            return self._decide(pos.pair, "SELL_FAILED", f"{reason}: invalid execution price {ref_price!r}")
        cid = new_client_id()
        self.ledger["client_ids"].append(cid)
        base_reason = reason.split(":", 1)[-1]
        slip = self.settings.stop_slippage_pct if base_reason in STOP_REASONS else None
        res = self.executor.market_order(pos.pair, "sell", pos.qty, ref_price, client_id=cid, slippage_pct=slip)
        if not res.ok:
            self.ledger["pending_exits"][pos.pair] = reason
            self.ledger["failed_orders"].append(res.to_dict())
            return self._decide(pos.pair, "SELL_FAILED", f"{reason}: {res.error}", price=ref_price)
        fee_rate = res.fee / (res.qty * res.price) if res.qty and res.price else self.executor.fee_rate
        sold_all = abs(res.qty - pos.qty) <= 1e-12
        pos_for_record = pos
        if not sold_all:  # precision floor left dust; record the sold part
            pos_for_record = Position.from_dict({**pos.to_dict(), "qty": res.qty,
                                                 "entry_fee": pos.entry_fee * res.qty / pos.qty})
        rec = close_trade_record(pos_for_record, res.price, fee_rate, self.now_fn().isoformat(), reason)
        rec["client_id"] = res.client_id
        rec["mode"] = self.settings.mode
        self.ledger["cash"] += res.qty * res.price - res.fee
        self.ledger["trades"].append(rec)
        self.ledger["pending_exits"].pop(pos.pair, None)
        if sold_all:
            self.ledger["positions"].pop(pos.pair, None)
        else:
            rest = Position.from_dict({**pos.to_dict(), "qty": pos.qty - res.qty,
                                       "entry_fee": pos.entry_fee - pos_for_record.entry_fee})
            self._store_position(rest)
        self.rotation.update(self.ledger["trades"], self.now_fn())
        return self._decide(pos.pair, "SELL", reason, price=res.price, qty=res.qty, pnl=rec["pnl"],
                            client_id=res.client_id)

    def _ceiling_block(self) -> str:
        """Reason new entries are refused by the hard open-position ceiling, or "" if they are not."""
        n = len(self.ledger["positions"])
        if n >= MAX_OPEN_POSITIONS_CEILING:
            return (f"open-position ceiling reached ({n} open; hard limit {MAX_OPEN_POSITIONS_CEILING}, which no "
                    "setting can raise)")
        return ""

    def _hold_block(self) -> str:
        """Reason new entries are on hold after a kill-switch clear (see core.safety_halt), or "".

        Two sources, either one blocks: the GLOBAL hold next to the shared kill-switch file (covers every account
        sharing that kill switch, including accounts created after the clear, in every process), and this ledger's own
        hold record. Read fresh on every call, so a running process sees a hold set by another one."""
        hold = global_entry_hold(self.settings.risk.kill_switch_file) or self.ledger.get("entry_hold")
        if not hold:
            return ""
        reason = hold.get("reason") if isinstance(hold, dict) else None
        return f"entries on hold: {reason or 'kill switch was cleared; resume entries with the guarded action'}"

    def _buy(self, pair: str, row: pd.Series, ref_price: float, bar_volume: Optional[float] = None) -> Dict[str, Any]:
        ceiling = self._ceiling_block() or self._hold_block()   # last line of defence for any caller of this path
        if ceiling:
            return self._decide(pair, "BLOCKED", ceiling)
        rules = self.settings.exit_rules
        atr = float(row["ATR"])
        if not valid_price(ref_price) or not (math.isfinite(atr) and atr > 0):
            return self._decide(pair, "SKIP", f"invalid execution inputs (price {ref_price!r}, ATR {atr!r})")
        fee = self.executor.fee_for(pair)
        stop = ref_price - rules.stop_atr_mult * atr
        info = self.executor.markets.get(pair)
        volume_cap = (self.settings.max_volume_participation * bar_volume
                      if self.settings.max_volume_participation and bar_volume is not None
                      and bar_volume == bar_volume else None)
        caps = [c for c in (volume_cap, self._buy_depth.get(pair)) if c is not None]
        # The fill pays the executor's slippage, which the frozen sizing rule's cash cap does not include.
        spendable = self.ledger["cash"] / (1 + self.executor.slippage_pct)
        size = self.risk.position_size(self.equity(), spendable, ref_price, stop,
                                       self.open_exposure(), fee,
                                       min_amount=info.min_amount if info else 0.0,
                                       amount_precision=info.base_precision if info else None,
                                       stop_slippage_pct=self.settings.stop_slippage_pct,
                                       max_qty=min(caps) if caps else None)
        meta = dict(signal=float(row["signal"]), confidence=float(row["confidence"]),
                    regime=str(row["regime"]), strategy=str(row["strategy"]), price=ref_price)
        if not size.ok:
            return self._decide(pair, "SKIP", f"sizing: {size.reason}", **meta)
        cid = new_client_id()
        self.ledger["client_ids"].append(cid)
        res = self.executor.market_order(pair, "buy", size.qty, ref_price, client_id=cid)
        if not res.ok:
            self.ledger["failed_orders"].append(res.to_dict())
            return self._decide(pair, "BUY_FAILED", res.error, **meta)
        # Levels are set from the actual fill price.
        stop_fill = res.price - rules.stop_atr_mult * atr
        # Timestamps come from the trader's clock, the same one candles are compared against.
        pos = Position(pair=pair, qty=res.qty, entry_price=res.price, entry_time=self.now_fn().isoformat(),
                       entry_fee=res.fee,
                       atr_at_entry=atr, stop_loss=stop_fill, take_profit=res.price + rules.tp_atr_mult * atr,
                       trail_mult=rules.trail_atr_mult if rules.use_trailing else 0.0, highest=res.price,
                       trailing_stop=max(0.0, res.price - rules.trail_atr_mult * atr) if rules.use_trailing else 0.0,
                       strategy=meta["strategy"], regime=meta["regime"], confidence=meta["confidence"])
        pos.risk_amount = planned_risk(res.qty, res.price, stop_fill, fee, self.settings.stop_slippage_pct)
        self.ledger["cash"] -= res.qty * res.price + res.fee
        self._store_position(pos)
        meta["price"] = res.price
        return self._decide(pair, "BUY", size.reason, qty=res.qty, client_id=res.client_id,
                            stop_loss=pos.stop_loss, take_profit=pos.take_profit, **meta)

    # -------------------------------------------------------------- step
    def reload(self) -> None:
        """Re-read the ledger from disk (another process may have advanced it)."""
        self.ledger = self._load()
        self.executor.remember(self.ledger.get("client_ids", []))
        self.rotation.load(self.ledger.get("rotation"))

    def step(self, pairs: List[str]) -> List[Dict[str, Any]]:
        with ledger_lock(self.ledger_path):
            self.reload()
            return self._step(pairs)

    def _step(self, pairs: List[str]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        self._step_time = self.now_fn().isoformat()
        self._price_problem = {}
        self._fresh = set()   # pairs that got a fresh price during this step
        self._roll_day()
        issues = self.reconcile()
        self._entry_block = f"ledger reconciliation failed: {'; '.join(issues)}" if issues else ""
        if issues:
            logger.error(self._entry_block)
        hold = self._hold_block()   # set by core.safety_halt when the kill switch is cleared; exits still run
        if hold:
            self._entry_block = f"{self._entry_block}; {hold}" if self._entry_block else hold
        selected = list(pairs)
        self._release_unselected_recoveries(selected)
        held = list(self.ledger["positions"])
        # Open positions first, selected or not: exits never depend on the pair selection, and no entry is
        # decided until every open position has been checked for a fresh price.
        for pair in held:
            out.extend(self._safe_process(pair, selected=pair in selected))
        out.extend(self._update_unpriced())
        for pair in selected:
            if pair not in held:
                out.extend(self._safe_process(pair, selected=True))
        eq = self.equity()
        reliable = not self.ledger["unpriced"]
        risk_eq = self.equity(conservative=True)
        if reliable:   # a stale mark must never raise the high-water mark
            self.ledger["peak_equity"] = max(self.ledger["peak_equity"], eq)
        self.ledger["equity_history"].append({"time": self.now_fn().isoformat(), "equity": eq,
                                              "cash": self.ledger["cash"], "reliable": reliable})
        if self.risk.drawdown_hit(risk_eq, self.ledger["peak_equity"]) and not self.risk.kill_switch_active():
            note = "" if reliable else " (unpriced positions valued at their stop)"
            self.risk.engage_kill_switch(f"max drawdown hit: equity {risk_eq:.2f}{note}")
            out.append(self._decide("*", "HALT", f"max drawdown reached{note}; kill switch engaged"))
        self.save()
        return out

    def _safe_process(self, pair: str, selected: bool) -> List[Dict[str, Any]]:
        _touch(self.ledger_path + ".lock")  # heartbeat: a long step must not look like a crashed holder
        try:
            return self._process_pair(pair, selected=selected)
        except Exception as exc:  # one bad pair must not stop the others
            logger.exception("paper step failed for %s", pair)
            if pair in self.ledger["positions"]:
                # Fail closed: a price marked before the failure must not make this step's monitoring of the
                # position look complete. _update_unpriced flags it and new entries stay blocked.
                self._fresh.discard(pair)
                self._price_problem[pair] = f"position management failed ({type(exc).__name__}: {exc})"
            return [self._decide(pair, "ERROR", f"{type(exc).__name__}: {exc}")]

    def _update_unpriced(self) -> List[Dict[str, Any]]:
        """Flag open positions that got no fresh price this step; block entries while any exist."""
        out: List[Dict[str, Any]] = []
        unpriced = self.ledger.setdefault("unpriced", {})
        open_now = set(self.ledger["positions"])
        for pair in [p for p in unpriced if p not in open_now]:
            unpriced.pop(pair)   # closed this step
        for pair in sorted(open_now):
            info = self.ledger.get("price_info", {})
            entry = info.get(pair) if isinstance(info, dict) else None
            if pair in self._fresh:
                if unpriced.pop(pair, None) is not None:
                    source = entry.get("source") if isinstance(entry, dict) else None
                    out.append(self._decide(pair, "PRICED", f"fresh price restored ({source}); "
                                                            "position marked to market again"))
                continue
            reason = self._price_problem.get(pair, "no fresh price this step")
            age = self.price_age_seconds(pair)
            if pair not in unpriced:
                logger.critical("paper %s: open position has no fresh price (%s); new entries blocked",
                                pair, reason)
                out.append(self._decide(pair, "UNPRICED", f"{reason}; equity unreliable, new entries blocked",
                                        last_price=self.ledger["last_prices"].get(pair), price_age_s=age))
            else:
                logger.warning("paper %s: still no fresh price (%s)", pair, reason)
            unpriced[pair] = {"since": unpriced.get(pair, {}).get("since", self._step_time), "reason": reason}
        if not isinstance(self.ledger.get("price_info", {}), dict):   # exits still run; nothing new is opened on it
            block = "the ledger's price_info is not a table, so price ages are unknown"
            self._entry_block = f"{self._entry_block}; {block}" if self._entry_block else block
        if unpriced:
            block = "open position(s) without a fresh price: " + ", ".join(sorted(unpriced))
            self._entry_block = f"{self._entry_block}; {block}" if self._entry_block else block
        return out

    def _live_quote(self, pair: str):
        """(ref, bid, ask, source, problem) from the live feed. ``source`` is None if there is no fresh price;
        ``problem`` is empty when no live feed is configured at all."""
        if self.quote_fn is not None:
            try:
                q = self.quote_fn(pair)
                bid, ask = float(q.bid), float(q.ask)
                if not (valid_price(bid) and valid_price(ask) and bid < ask):   # finite, > 0, bid < ask
                    raise ValueError(f"invalid quote {bid}/{ask}")
                mid = (bid + ask) / 2
                if not valid_price(mid):
                    raise ValueError(f"invalid quote midpoint {mid}")
                depth = getattr(q, "max_buy_qty", None)
                if depth is None:
                    self._buy_depth.pop(pair, None)
                else:
                    self._buy_depth[pair] = float(depth)
                return mid, bid, ask, "quote", ""
            except Exception as exc:
                self._buy_depth.pop(pair, None)
                return None, None, None, None, f"no fresh quote ({type(exc).__name__}: {exc})"
        if self.price_fn is not None:
            try:
                px = float(self.price_fn(pair))
                if not valid_price(px):   # rejects NaN, +inf, -inf, 0 and negatives
                    raise ValueError(f"invalid price {px}")
                return px, None, None, "ticker", ""
            except Exception as exc:
                logger.warning("ticker failed for %s: %s", pair, exc)
                return None, None, None, None, f"no fresh ticker ({type(exc).__name__}: {exc})"
        return None, None, None, None, ""

    def _latest_price_exit(self, pos: Position, ref_sell: float) -> Optional[Dict[str, Any]]:
        if ref_sell <= pos.effective_stop:
            return self._sell(pos, ref_sell, "trailing_stop" if pos.trailing_stop > pos.stop_loss else "stop_loss")
        if ref_sell >= pos.take_profit:
            return self._sell(pos, ref_sell, "take_profit")
        return None

    def _manage_without_candles(self, pos: Position, data_err: str) -> List[Dict[str, Any]]:
        """Candles failed for a pair with an open position: check stop / take-profit against a live price."""
        ref, bid, ask, source, problem = self._live_quote(pos.pair)
        if source is None:
            self._price_problem[pos.pair] = f"{data_err}; {problem or 'no live price feed'}"
            return [self._decide(pos.pair, "DATA_ERROR", f"{data_err}; position kept, stop cannot be checked")]
        self._mark(pos.pair, ref, source)
        ref_sell = bid if bid else ref
        if pos.pair in self.ledger["pending_exits"]:
            return [self._sell(pos, ref_sell, "retry:" + self.ledger["pending_exits"][pos.pair])]
        done = self._latest_price_exit(pos, ref_sell)
        if done is not None:
            return [done]
        return [self._decide(pos.pair, "HOLD", f"{data_err}; stop and take-profit checked against the live "
                                               "price, signal exit not evaluated", price=ref)]

    def _process_pair(self, pair: str, selected: bool = True) -> List[Dict[str, Any]]:
        s = self.settings
        pos = self.positions.get(pair)
        try:
            df = self.data_fn(pair, s.interval, s.lookback)
        except Exception as exc:
            if pos is None:
                raise
            return self._manage_without_candles(pos, f"candles unavailable ({type(exc).__name__}: {exc})")
        if df is None or (isinstance(df, pd.DataFrame) and len(df) < 60):
            err = f"insufficient data ({0 if df is None else len(df)} bars)"
            if pos is not None:
                return self._manage_without_candles(pos, err)
            return [self._decide(pair, "DATA_ERROR", err)]
        err = self._ohlcv_problem(df, pair) or self._candle_problem(df, pair)
        if err:   # before signals, marks, bar replay and last_bar: an untrusted candle must reach none of them
            logger.error("paper %s: candles refused (%s)", pair, err)
            if pos is not None:
                return self._manage_without_candles(pos, err)
            return [self._decide(pair, "DATA_ERROR", err)]
        sig = generate_signals(df, strategy=s.strategy, threshold=s.threshold, params=s.signal_params,
                               indicator_params=s.indicator_params)
        last = sig.iloc[-1]
        last_ms = int(df["created_at"].iloc[-1])
        prev_ms = self.ledger["last_bar"].get(pair)
        new_bar = prev_ms is None or last_ms > prev_ms
        ref, bid, ask, source, quote_problem = self._live_quote(pair)
        observed_at = None
        if source is None:
            # No live price: the latest completed close stands in only if that candle is not stale. Its
            # observation time is the candle's close, not the time we processed it.
            ref = float(df["Close"].iloc[-1])
            stale = self._stale_reason(last_ms, s.interval)
            if not stale:
                source, observed_at = "candle", self._candle_close_time(last_ms)
            else:
                self._price_problem[pair] = "; ".join(x for x in (quote_problem, stale) if x)
        fresh = source is not None
        if fresh:
            self._mark(pair, ref, source, observed_at)
        ref_sell = bid if bid else ref   # selling hits the bid
        ref_buy = ask if ask else ref    # buying lifts the ask
        decisions: List[Dict[str, Any]] = []

        if pos is not None:
            if pair in self.ledger["pending_exits"]:
                if fresh:   # never retry an exit at a price we cannot trust
                    decisions.append(self._sell(pos, ref_sell, "retry:" + self.ledger["pending_exits"][pair]))
                self.ledger["last_bar"][pair] = last_ms
                return decisions
            entry_ms = int(pd.Timestamp(pos.entry_time).value // 10**6)
            step_ms = self._step_ms(s.interval)
            # Every completed bar not yet processed that was open at or after the entry. An entry near the bar's open
            # is exposed to that whole bar. After a late entry, only the fill and the close are known to follow it.
            new_bars = df[(df["created_at"] > (prev_ms or 0)) & (df["created_at"] + step_ms > entry_ms)]
            for _, bar in new_bars.iterrows():
                if bar["created_at"] < entry_ms and entry_ms - bar["created_at"] > ENTRY_BAR_FULL_RANGE * step_ms:
                    bar_open, bar_high, bar_low = (pos.entry_price, max(pos.entry_price, bar["Close"]),
                                                   min(pos.entry_price, bar["Close"]))
                elif bar["created_at"] < entry_ms:
                    bar_open, bar_high, bar_low = pos.entry_price, bar["High"], bar["Low"]
                else:
                    bar_open, bar_high, bar_low = bar["Open"], bar["High"], bar["Low"]
                reason, raw = check_exit(pos, bar_open, bar_high, bar_low, s.exit_rules)
                if reason:
                    self._store_position(pos)
                    self.ledger["last_bar"][pair] = last_ms
                    if not fresh:   # no trustworthy market price: the exit waits for one, at whatever it then is
                        self.ledger["pending_exits"][pair] = reason
                        return decisions
                    # We are executing now: never assume a better price than the current market.
                    px = ref_sell if raw is None else min(raw, ref_sell)
                    decisions.append(self._sell(pos, px, reason))
                    return decisions
            self._store_position(pos)
            self.ledger["last_bar"][pair] = last_ms
            if not fresh:   # flagged UNPRICED by _update_unpriced; no exit at a stale price
                return decisions
            done = self._latest_price_exit(pos, ref_sell)
            if done is not None:
                decisions.append(done)
            elif new_bar and bool(last["exit"]):
                decisions.append(self._sell(pos, ref_sell, "signal_exit"))
            elif new_bar:
                why = "position open" if selected else "position open (pair not selected: managing exits only)"
                decisions.append(self._decide(pair, "HOLD", why, signal=float(last["signal"]),
                                              price=ref, regime=str(last["regime"])))
            return decisions

        pending = self.ledger["pending_entry_quotes"]
        pending_recs = self.ledger["pending_entry_records"]
        retrying = not new_bar and last_ms == prev_ms and pending.get(pair) == last_ms
        if not (new_bar or retrying):
            return decisions
        held = pending_recs.pop(pair, None)   # shadow record of the signal awaiting a quote, if any
        if pair in pending and pending[pair] != last_ms:
            # A newer candle replaced an entry signal that never got a usable quote: journal it once.
            self._shadow_missed(pair, held, "entry quote recovery superseded by a newer candle")
            held = None
        self.ledger["last_bar"][pair] = last_ms
        step_ms = self._step_ms(s.interval)
        age_ms = int(self.now_fn().timestamp() * 1000) - (last_ms + step_ms)
        retry_window_open = 0 <= age_ms < step_ms
        pending.pop(pair, None)
        meta = dict(signal=float(last["signal"]), confidence=float(last["confidence"]),
                    regime=str(last["regime"]), strategy=str(last["strategy"]), price=ref,
                    candle_ms=last_ms, atr=float(last["ATR"]) if last["ATR"] == last["ATR"] else None,
                    ask=ask, bid=bid)
        is_opportunity = bool(last["entry"])

        def reject(action: str, reason: str) -> List[Dict[str, Any]]:
            rec = self._decide(pair, action, reason, **meta)
            if is_opportunity and self.on_rejected is not None:
                self.on_rejected({**rec, "interval": s.interval, "ref_buy": ref_buy})
            return [rec]

        def missed_rec(reason: str) -> Dict[str, Any]:
            # Shadow payload for a signal that has no executable quote. The tracker prices it from the candle
            # reference, as for any other quote failure; it stays counterfactual and never touches paper PnL.
            return {"time": self.now_fn().isoformat(), "pair": pair, "action": "DATA_STALE", "reason": reason,
                    "mode": self.settings.mode, **meta, "interval": s.interval, "ref_buy": ref}

        if retrying and not retry_window_open:
            out = self._decide(pair, "DATA_STALE", "entry quote recovery expired", **meta)
            self._shadow_missed(pair, held or missed_rec(""), "entry quote recovery expired")
            return [out]
        stale = self._stale_reason(last_ms, s.interval)
        if stale:
            why = "latest candle too old" if stale == STALE_CANDLE else stale
            return reject("DATA_STALE", f"{why} (source: {df.attrs.get('source', 'unknown')}); no new entries")
        gaps = missing_candles(df, s.interval, last_n=s.gap_check_bars)
        if gaps:
            return reject("DATA_GAP", f"{gaps} missing candle(s) in the last {s.gap_check_bars} bars; "
                                      "indicators unreliable, no new entries")
        if not is_opportunity:
            return [self._decide(pair, "WAIT", "no entry signal", **meta)]
        in_trading_window = not s.trading_window.get("enabled") or within_trading_hours(
            {"trading_windows": s.trading_window}, self.now_fn()
        )
        if quote_problem:
            if retry_window_open and in_trading_window:
                pending[pair] = last_ms
                reason = f"{quote_problem}; awaiting a fresh quote"
                pending_recs[pair] = held or missed_rec(reason)   # keep the first failure's record
                if retrying:
                    return decisions
                return [self._decide(pair, "DATA_STALE", reason, **meta)]
            return reject("DATA_STALE", quote_problem)
        if getattr(self, "_entry_block", ""):
            return reject("BLOCKED", self._entry_block)
        if self.entry_gate is not None:
            allowed, why = self.entry_gate(pair, last, df)
            if not allowed:
                return reject("REJECTED", why)
        if not in_trading_window:
            return reject("SKIP", "outside configured trading window")
        if self.rotation.is_benched(meta["strategy"], self.now_fn()):
            return reject("SKIP", f"strategy {meta['strategy']} benched by rotation")
        if s.use_ml and self.ml_bundle is not None:
            from core.ml_filter import predict_proba
            proba = float(predict_proba(self.ml_bundle, sig).iloc[-1])
            meta["ml_proba"] = proba
            meta["ml_validated"] = self.ml_status == "validated"
            if proba == proba and not 0.0 <= proba <= 1.0:      # NaN (undefined features) is filtered below
                return reject("ERROR", f"ML filter returned {proba!r}, which is not a probability; entry refused")
            if not proba >= s.ml_threshold:
                return reject("FILTERED", f"ml proba {proba:.2f} < {s.ml_threshold}")
        ok, why = self.risk.can_open(pair, list(self.ledger["positions"]), self.equity(),
                                     self.ledger["day_start_equity"], self.ledger["peak_equity"])
        if ok:
            spread = (ask - bid) / ask if ask and bid else 0.0   # a round trip buys the ask and sells the bid
            ok, why = self.risk.costs_acceptable(ref_buy, ref_buy - s.exit_rules.stop_atr_mult * float(last["ATR"]),
                                                 self.executor.fee_for(pair), s.slippage_pct + spread,
                                                 s.stop_slippage_pct)
        if not ok:
            return reject("BLOCKED", why)
        ceiling = self._ceiling_block()   # only reachable when settings allow more than the hard ceiling
        if ceiling:
            return reject("BLOCKED", ceiling)
        vol = float(df["Volume"].iloc[-1]) if "Volume" in df.columns else None
        out = self._buy(pair, last, ref_buy, vol)
        out.setdefault("bid", bid)       # the quote the fill was made against (execution-quality monitoring)
        out.setdefault("ask", ask)
        if out["action"] != "BUY" and self.on_rejected is not None:
            self.on_rejected({**out, **{k: v for k, v in meta.items() if k not in out},
                              "interval": s.interval, "ref_buy": ref_buy})
        return [out]

    @staticmethod
    def _step_ms(interval: str) -> int:
        return candle_interval_ms(interval, "core.paper_trader.PaperTrader")

    def _ohlcv_problem(self, df: Any, pair: str) -> str:
        """Why the prices (or volumes, if given) in this candle table cannot be trusted, or "".

        Every row of every column the trader uses is checked. Nothing is converted, dropped or repaired. Volume is
        optional, as for the callers; when present its newest value caps the order size, so it must be a real one."""
        where = f"candles for {pair} {self.settings.interval}"
        if not isinstance(df, pd.DataFrame):
            return f"{where}: expected a candle table, got {type(df).__name__}"
        where += f" (source: {df.attrs.get('source', 'unknown')})"
        times = df["created_at"] if "created_at" in df.columns else None

        def rows(bad: np.ndarray, what: Callable[[int], str]) -> str:
            i = int(bad.argmax())
            stamp = str(times.iloc[i])[:60] if isinstance(times, pd.Series) else "unknown"
            return f"{where} row {i} (timestamp {stamp}): {what(i)}; {int(bad.sum())} of {len(bad)} candle(s)"

        numbers: Dict[str, np.ndarray] = {}
        for name in PRICE_COLUMNS + ("Volume",):
            if name not in df.columns:
                if name == "Volume":
                    continue
                return f"{where}: {name} is missing"
            col = df[name]
            if isinstance(col, pd.DataFrame):   # a repeated or nested column label: no single value per candle
                return f"{where}: {name} is duplicated or nested ({col.shape[1]} columns), so its value is ambiguous"
            kinds, values = pd.api.types, col.tolist()
            missing = col.isna().to_numpy(dtype=bool)
            if missing.any():
                return rows(missing, lambda i: f"{name} {repr(values[i])[:60]} has no value (non-finite)")
            numeric = kinds.is_numeric_dtype(col) and not kinds.is_bool_dtype(col) and not kinds.is_complex_dtype(col)
            if not numeric:   # name a bad value if there is one; numbers kept as objects break the indicators too
                wrong = np.array([not kinds.is_object_dtype(col) or isinstance(x, (bool, np.bool_))
                                  or not isinstance(x, (int, float, np.integer, np.floating)) for x in values], dtype=bool)
                if wrong.any():
                    return rows(wrong, lambda i: f"{name} {repr(values[i])[:60]} is not a number ({col.dtype})")
                return f"{where}: {name} is not a numeric column ({col.dtype})"
            try:
                v = numbers[name] = col.to_numpy(dtype=float)
            except (OverflowError, TypeError, ValueError) as exc:
                return f"{where}: {name} cannot be read as numbers ({type(exc).__name__}: {str(exc)[:60]})"
            bad = ~np.isfinite(v)
            if bad.any():
                return rows(bad, lambda i: f"{name} {values[i]!r} is non-finite")
            bad = v < 0 if name == "Volume" else v <= 0
            if bad.any():
                return rows(bad, lambda i: f"{name} {values[i]!r} is {'negative' if name == 'Volume' else 'not above zero'}")
        o, h, lo, c = (numbers[n] for n in PRICE_COLUMNS)

        def shown(i: int) -> str:
            return f"Open {o[i]}, High {h[i]}, Low {lo[i]}, Close {c[i]}"

        bad = h < np.maximum(np.maximum(o, c), lo)
        if bad.any():
            return rows(bad, lambda i: f"High is below Open, Low or Close ({shown(i)})")
        bad = lo > np.minimum(o, c)
        if bad.any():
            return rows(bad, lambda i: f"Low is above Open or Close ({shown(i)})")
        return ""

    @staticmethod
    def _time_column_problem(df: pd.DataFrame, name: str) -> str:
        """Why time column ``name`` (present in ``df``) cannot be read value by value, or "" (dtype rules are the caller's)."""
        col = df[name]
        if isinstance(col, pd.DataFrame):      # a repeated or nested column label: no single time per candle
            return f": {name} is duplicated or nested ({col.shape[1]} columns), so the candle time is ambiguous"
        missing = col.isna().to_numpy(dtype=bool)
        if missing.any():
            return f" row {int(missing.argmax())}: {name} has no value"
        if name == "created_at" and not pd.api.types.is_integer_dtype(col):
            for i, x in enumerate(col.tolist()):
                whole = isinstance(x, (int, np.integer)) or (isinstance(x, float) and x.is_integer())
                if isinstance(x, bool) or not whole:
                    return f" row {i}: {name} {repr(x)[:60]} is not whole milliseconds ({col.dtype})"
            return f": {name} is not whole milliseconds stored as integers ({col.dtype})"
        return ""

    def _candle_problem(self, df: pd.DataFrame, pair: str) -> str:
        """Why these candles' times cannot be trusted, or "". Prices are checked by ``_ohlcv_problem``."""
        where = f"candles for {pair} {self.settings.interval} (source: {df.attrs.get('source', 'unknown')})"
        try:
            step_ms = self._step_ms(self.settings.interval)
        except ValueError as exc:
            return f"{where}: {exc}"
        now = self.now_fn()
        if not isinstance(now, datetime) or now.utcoffset() is None:
            return f"{where}: the trader clock is not a time with a time zone"
        now_ms = int(now.timestamp() * 1000)
        if "created_at" not in df.columns:
            return f"{where}: created_at is missing, so completion cannot be checked"
        for name in ("created_at", "timestamp"):
            if name in df.columns:
                problem = self._time_column_problem(df, name)
                if problem:
                    return where + problem
        opens = [int(x) for x in df["created_at"].tolist()]
        for i, stamp in enumerate(opens):
            at = f"{where} row {i} (timestamp {stamp})"
            if stamp < 0:
                return f"{at}: negative time"
            if i and stamp <= opens[i - 1]:
                return f"{at}: not after the previous row"
            if stamp > now_ms:
                return f"{at}: future candle, opens {stamp - now_ms} ms after the clock {now_ms}"
            if stamp + step_ms > now_ms:
                return f"{at}: incomplete candle, closes {stamp + step_ms - now_ms} ms after the clock {now_ms}"
        if "timestamp" in df.columns:
            if not isinstance(df["timestamp"].dtype, pd.DatetimeTZDtype):
                return f"{where}: timestamp column is not UTC time ({df['timestamp'].dtype})"
            wrong = (df["timestamp"] != pd.to_datetime(df["created_at"], unit="ms", utc=True)).to_numpy()
            if wrong.any():
                i = int(wrong.argmax())
                return f"{where} row {i} (timestamp {opens[i]}): timestamp column does not match created_at"
        prev_ms = self.ledger["last_bar"].get(pair)
        if prev_ms is None and pair in self.ledger["last_bar"]:     # a saved null is not "never processed": it would replay every bar
            return (f"{where}: the ledger's last processed candle is null, so new candles cannot be told from processed ones")
        if prev_ms is not None and (isinstance(prev_ms, bool) or not isinstance(prev_ms, (int, np.integer)) or prev_ms < 0):
            return (f"{where}: the ledger's last processed candle {repr(prev_ms)[:60]} is not a whole non-negative millisecond "
                    "time, so new candles cannot be told from processed ones")
        if prev_ms is not None and prev_ms > now_ms:
            return (f"{where}: the ledger's last processed candle {prev_ms} is in the future of the clock {now_ms}, so new "
                    "candles cannot be told from processed ones")
        if prev_ms is not None and opens[-1] < prev_ms:
            return (f"{where} row {len(opens) - 1} (timestamp {opens[-1]}): older than the last processed candle {prev_ms}; no "
                    "bar replayed, no entry, last processed candle unchanged")
        return ""

    def _stale_reason(self, last_open_ms: int, interval: str) -> str:
        """Why the newest candle cannot be used now, or "". Only a completed candle at most two intervals old is usable."""
        step_ms = self._step_ms(interval)
        now_ms = int(self.now_fn().timestamp() * 1000)
        age_ms = now_ms - (last_open_ms + step_ms)
        if age_ms < 0:
            return (f"latest candle {last_open_ms} ({interval}) is not completed: it closes {-age_ms} ms after the clock "
                    f"{now_ms}")
        return STALE_CANDLE if age_ms > 2 * step_ms else ""

    def _is_stale(self, last_open_ms: int, interval: str) -> bool:
        """True unless the candle is completed and at most two intervals behind the clock."""
        reason = self._stale_reason(last_open_ms, interval)
        if reason and reason != STALE_CANDLE:
            logger.error("paper: %s", reason)
        return bool(reason)

    # ---------------------------------------------------- safety tooling
    def emergency_stop(self, reason: str = "manual emergency stop") -> List[Dict[str, Any]]:
        """Engage the kill switch and close every paper position, at a fresh price where one can be had.

        Each close records where its price came from (``price_source``) and how old it was
        (``price_age_s``). Without a fresh price the last known one is used and the close is marked
        ``stale_price``; an emergency exit is never postponed for want of a price."""
        self.risk.engage_kill_switch(reason)
        with ledger_lock(self.ledger_path):
            self.reload()
            return self._close_all(reason)

    def _close_all(self, reason: str) -> List[Dict[str, Any]]:
        self._step_time = self.now_fn().isoformat()
        self._fresh = set()
        out = []
        for pair, pos in self.positions.items():
            ref, bid, _, source, problem = self._live_quote(pair)
            if source is not None:
                self._mark(pair, ref, source)
                px, age, stale = (bid if bid else ref), 0.0, False
            else:
                px = self._mark_price(pair, pos, self.ledger["last_prices"])
                age = self.price_age_seconds(pair)
                source = "last_known" if valid_price(self.ledger["last_prices"].get(pair)) else "entry_price"
                stale = True
                logger.critical("emergency stop %s: no fresh price (%s); closing at %s price %s",
                                pair, problem or "no live feed", source, px)
            rec = self._sell(pos, px, "emergency_stop")
            extra = {"price_source": source, "price_age_s": age, "stale_price": stale}
            rec.update(extra)
            if rec["action"] == "SELL" and self.ledger["trades"]:
                self.ledger["trades"][-1].update(extra)
            out.append(rec)
        unpriced = self.ledger.setdefault("unpriced", {})
        for pair in [p for p in unpriced if p not in self.ledger["positions"]]:
            unpriced.pop(pair)   # closed
        self.save()
        return out

    def reconcile(self) -> List[str]:
        """Check the ledger's internal consistency. Returns a list of problems (empty = OK)."""
        led = self.ledger
        issues = []
        realised = sum(float(t["pnl"]) for t in led["trades"])
        open_cost = sum(p.cost_basis for p in self.positions.values())
        expected_cash = led["initial_capital"] + realised - open_cost
        if abs(expected_cash - led["cash"]) > max(1e-6, 1e-9 * led["initial_capital"]):
            issues.append(f"cash {led['cash']:.8f} != expected {expected_cash:.8f}")
        if led["cash"] < -1e-9:
            issues.append(f"negative cash {led['cash']}")
        for pair, pos in self.positions.items():
            if pos.pair != pair:
                issues.append(f"position key {pair} != position pair {pos.pair}")
            if pos.qty <= 0:
                issues.append(f"{pair}: non-positive qty {pos.qty}")
            if pos.stop_loss >= pos.entry_price:
                issues.append(f"{pair}: stop {pos.stop_loss} not below entry {pos.entry_price}")
        ids = [t.get("client_id") for t in led["trades"] if t.get("client_id")]
        if len(ids) != len(set(ids)):
            issues.append("duplicate client_id in trade history")
        return issues

    def metrics(self) -> Dict[str, Any]:
        trades = pd.DataFrame(self.ledger["trades"])
        eq = self.equity()
        init = self.ledger["initial_capital"]
        out = {"equity": eq, "cash": self.ledger["cash"], "initial_capital": init,
               "total_return_pct": (eq / init - 1) * 100 if init else 0.0,
               "open_positions": len(self.ledger["positions"]), "trades": len(trades),
               "unrealised_pnl": sum(p.unrealised_pnl(self._mark_price(k, p, self.ledger["last_prices"]),
                                                      self.executor.fee_rate)
                                     for k, p in self.positions.items()),
               "kill_switch": self.risk.kill_switch_active(), "mode": self.settings.mode,
               "ml_filter": self.ml_status,
               "unpriced_positions": sorted(self.ledger.get("unpriced", {})),
               "equity_reliable": not self.ledger.get("unpriced"),
               "equity_conservative": self.equity(conservative=True),
               "price_age_s": {k: self.price_age_seconds(k) for k in self.ledger["positions"]}}
        if len(trades):
            out.update({"realised_pnl": float(trades["pnl"].sum()),
                        "win_rate_pct": float((trades["pnl"] > 0).mean() * 100),
                        "avg_return_pct": float(trades["return_pct"].mean()),
                        "fees_paid": float(trades["fees"].sum())})
        else:
            out.update({"realised_pnl": 0.0, "win_rate_pct": 0.0, "avg_return_pct": 0.0, "fees_paid": 0.0})
        hist = pd.DataFrame(self.ledger["equity_history"])
        archived = self.ledger.get("archived_equity") or {}
        worst = float(archived.get("max_drawdown_pct", 0.0))
        if len(hist):
            curve = hist["equity"].astype(float)
            peaks = curve.cummax()
            if archived.get("peak"):
                peaks = peaks.clip(lower=float(archived["peak"]))
            worst = max(worst, float(((peaks - curve) / peaks).max() * 100))
        out["max_drawdown_pct"] = worst
        return out
