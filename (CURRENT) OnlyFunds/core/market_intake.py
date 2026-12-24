"""Offline intake and preflight for manually supplied daily spot kline archives (paper-test setup).

**What it does:** reads only the files an operator places in a local bundle folder and lists in the bundle's
manifest. It checks them, then either accepts the whole bundle as write-once, content-addressed artifacts or
rejects it and keeps a rejection record. It never fetches anything: it has no network code, credentials, exchange
client, scheduler or LLM. It is deterministic: the same inputs and state always give the same result.

**Approved setup (``POLICY``; its SHA-256 is pinned in the state on first use, and a changed policy is refused):**
- source: daily spot kline archives for USDT pairs, 1d interval, as published in the public bulk archive and
  supplied by hand with their ``.CHECKSUM`` files;
- cost basis: regular-tier spot fees, with spread and slippage calibrated before evaluation. **No fee, spread or
  slippage value is set here.** Fresh data is refused until a calibration record with ``CALIBRATED`` evidence for
  every component is pinned (``pin-calibration``); ``ASSUMED`` values are refused;
- roles by bar open date (UTC), kept strictly apart:

| Role | Bars | Intake |
|---|---|---|
| EXPLORATION | up to 2024-12-31 | accepted (development and calibration only) |
| CONSUMED | 2025-01-01 to 2026-12-31 | **always refused** (the consumed test window; RL1's rule) |
| WARMUP | 2027-01-01 to 2027-04-30 (120 daily bars) | only from 2027-01-01 and only after calibration is pinned |
| HOLDOUT | from 2027-05-01 | only from 2027-05-01, after calibration, and continuing a full warm-up |

A bundle has one role. A bar from another role's window, a gap, an overlap or a conflict rejects the whole bundle.

**Bundle layout** (``<bundle>/INTAKE_MANIFEST.json``; every other file must be listed in it):

```
INTAKE_MANIFEST.json
<SYMBOL>/<SYMBOL>-1d-<YYYY-MM-DD>.zip            the archive, unedited
<SYMBOL>/<SYMBOL>-1d-<YYYY-MM-DD>.zip.CHECKSUM   its published checksum file ("<sha256>  <archive name>")
```

**State layout** (``--state-dir``; default ``state/market_intake``):
- ``POLICY.json``: written once;
- ``journal.jsonl``: append-only and hash-chained (RL0's scheme). It is the commit point: a batch, pin or rejection
  exists only once its journal line is written. Files written before an interrupted commit are reused on retry
  after a byte-for-byte comparison;
- ``raw/<sha256>``: every accepted archive, checksum file, manifest and calibration file, content-addressed;
- ``batches/<manifest sha256>/``: ``result.json`` plus one RL1-format CSV segment per symbol
  (``created_at,open,high,low,close,volume``, bar open in ms UTC);
- ``calibration/<sha256>.json``: the pinned calibration record;
- ``rejections/<sha256>.json``: one record per distinct rejection; an identical retry writes nothing new.

**Exit codes:** 0 accepted, already accepted, preflight passed, pinned or status OK; 2 rejected; 15 refused (state
integrity, changed policy, a state change during the command, unsafe state folder, lock busy or a usage error).

**Reads:** a command that reads many series uses one ``SeriesReader``: the ledger is verified once per command, each
series is re-hashed against it as it is read, and the ledger is verified again before anything is written from it.

**HOLDOUT stays sealed** except through one path (P4 ACCESS-PREP): the paper-test evaluator (``core.paper_access``),
after registration and all its gates, opens it **once** with ``open_holdout``. That writes an access record
(``access/<sha256>.json``: plan, registration, approval and anchor hashes, the window and the fingerprint of every
served series) and a ``HOLDOUT_OPENED`` journal line. Only a reader made with that record's hash serves HOLDOUT, only
for the listed series, unchanged, and only bars inside the window. A second access record (another plan, or the same
plan with different contents) is refused (``HOLDOUT_REUSED``), so the holdout is used once across all plans. REAL
access records are refused in this code version (``REAL_HOLDOUT_SERVING = False``); fixture records may list only
fixture symbols (``ZZ…USDT``).

Reused: RL1's bar checks and CSV format (``core.research_engine.datasets``) and RL0's write-once files, lock and
hash chain (``core.research_engine.jobs``). Neither is changed. Nothing outside the tests imports this module.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import stat
import sys
import zipfile
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from core.research_engine import datasets as RD
from core.research_engine.jobs import (GENESIS, OutputExists, StoreBusy, canonical, digest_line, held_lock, iso,
                                       parse_iso, sha256_bytes, utcnow, write_once_bytes)

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCHEMA = "of2.market_intake.v1"
MANIFEST_SCHEMA = "of2.intake_manifest.v1"
CALIBRATION_SCHEMA = "of2.cost_calibration.v1"
MANIFEST_NAME = "INTAKE_MANIFEST.json"
CALIBRATION_NAME = "COST_CALIBRATION.json"
DAY_MS = 86_400_000

EXPLORATION, CONSUMED, WARMUP, HOLDOUT = "EXPLORATION", "CONSUMED", "WARMUP", "HOLDOUT"
IMPORTABLE_ROLES = (EXPLORATION, WARMUP, HOLDOUT)
FRESH_ROLES = (WARMUP, HOLDOUT)
EXPLORATION_LAST = date.fromisoformat(RD.EXPLORATION_END)      # 2024-12-31 (RL1)
CONSUMED_FIRST = date.fromisoformat(RD.CONSUMED_FROM)          # 2025-01-01 (RL1 = research/hypotheses.py)
FRESH_FIRST = date(2027, 1, 1)
WARMUP_LAST = date(2027, 4, 30)
HOLDOUT_FIRST = date(2027, 5, 1)
WARMUP_BARS = 120
assert (WARMUP_LAST - FRESH_FIRST).days + 1 == WARMUP_BARS and HOLDOUT_FIRST == WARMUP_LAST + timedelta(days=1)
assert EXPLORATION_LAST + timedelta(days=1) == CONSUMED_FIRST < FRESH_FIRST

SOURCE_ID = "binance_spot_public_archive_daily_klines"
OPERATOR_STATEMENT = "I supplied these files exactly as downloaded; none was edited."
ARCHIVE_HEADER = ("open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,"
                  "taker_buy_quote_volume,ignore")
CALIBRATION_COMPONENTS = ("fee", "spread", "slippage")

POLICY: Dict[str, Any] = {
    "schema": "of2.paper_test_policy.v1",
    "approval": "user-approved paper-test setup (PM brief, 2026-11-08)",
    "source": {"id": SOURCE_ID, "publisher": "Binance public data archive (data.binance.vision)",
               "market": "spot", "quote": "USDT", "interval": "1d", "file_granularity": "daily",
               "retrieval": "manual download by the operator; never fetched by this code",
               "checksum": "the published <archive>.CHECKSUM file, SHA-256"},
    "cost_basis": {"venue": "binance_spot", "fee_basis": "regular_tier",
                   "spread_and_slippage": "calibrated before evaluation",
                   "values": "not set here: fresh data needs a pinned calibration with CALIBRATED evidence"},
    "roles": {EXPLORATION: {"last": EXPLORATION_LAST.isoformat()},
              CONSUMED: {"first": CONSUMED_FIRST.isoformat(), "last": (FRESH_FIRST - timedelta(days=1)).isoformat(),
                         "importable": False},
              WARMUP: {"first": FRESH_FIRST.isoformat(), "last": WARMUP_LAST.isoformat(), "bars": WARMUP_BARS},
              HOLDOUT: {"first": HOLDOUT_FIRST.isoformat()}},
    "fresh_data_eligible_from": "2027-01-01T00:00:00Z",
    "holdout_from": "2027-05-01T00:00:00Z",
    "calibration": {"components": list(CALIBRATION_COMPONENTS), "required_status": "CALIBRATED",
                    "data_role": EXPLORATION, "pinned_before": "2027-05-01T00:00:00Z"},
}

FRESH_FROM_DT = datetime(2027, 1, 1, tzinfo=timezone.utc)
HOLDOUT_FROM_DT = datetime(2027, 5, 1, tzinfo=timezone.utc)

# HOLDOUT access (P4): once, for one registered plan, by the paper-test evaluator only
ACCESS_SCHEMA = "of2.holdout_access.v1"
HOLDOUT_OPENER = "core.paper_access.evaluate"
REAL_HOLDOUT_SERVING = False        # a REAL holdout is never served by this code version
FIXTURE_SYMBOL_PREFIX = "ZZ"        # the fixture symbols (the calibration's FIXTURE_PREFIX; a test checks they agree)
MISSING_WAIT_DAYS = 7               # a day is due (and can be missing) 7 days after its bar closes

MAX_MANIFEST_BYTES = 64 << 20
MAX_ARCHIVE_BYTES = 1 << 20
MAX_MEMBER_BYTES = 64 << 10
MAX_CHECKSUM_BYTES = 4096
MAX_CALIBRATION_BYTES = 1 << 20
MAX_EVIDENCE_BYTES = 32 << 20
MAX_FILES = 100_000

SYMBOL_RE = re.compile(r"^[A-Z0-9]{1,26}USDT$")
ARCHIVE_PATH_RE = re.compile(r"^(?P<sym>[A-Z0-9]{1,30})/(?P=sym)-1d-(?P<day>\d{4}-\d{2}-\d{2})\.zip$")
EVIDENCE_PATH_RE = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]{0,120}(/[A-Za-z0-9_-][A-Za-z0-9._-]{0,120}){0,4}$")
CHECKSUM_RE = re.compile(r"([0-9a-fA-F]{64}) [ *]([^\r\n]+)(?:\r?\n)?")
DECIMAL_RE = re.compile(r"[0-9]+(\.[0-9]+)?")
INT_RE = re.compile(r"[0-9]+")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
PROTECTED_STATE = ("state/shadow", "state/shadow_experimental", "state/forward_deployments", "state/research_engine",
                   "data", "research", "logs", "core", "tests", "config")

EXIT_OK, EXIT_REJECTED, EXIT_REFUSED = 0, 2, 15


class Refusal(RuntimeError):
    """The command cannot run safely (state integrity, changed policy, unsafe state folder, lock busy)."""

    def __init__(self, code: str, detail: str):
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}")


def policy_sha256() -> str:
    return sha256_bytes(canonical(POLICY).encode())


def role_of(day: date) -> str:
    if day <= EXPLORATION_LAST:
        return EXPLORATION
    if day < FRESH_FIRST:
        return CONSUMED
    return WARMUP if day <= WARMUP_LAST else HOLDOUT


def default_state_dir() -> str:
    return os.path.join(os.environ.get("OF2_STATE_DIR") or os.path.join(APP_ROOT, "state"), "market_intake")


# ===================================================================================== small helpers
def _p(code: str, detail: str, file: Optional[str] = None) -> Dict[str, str]:
    out = {"code": code, "detail": detail}
    if file is not None:
        out["file"] = file
    return out


def _sorted(problems: List[Dict[str, str]]) -> List[Dict[str, str]]:
    uniq = {canonical(p): p for p in problems}
    return [uniq[k] for k in sorted(uniq, key=lambda k: (uniq[k].get("file", ""), uniq[k]["code"], k))]


def _strict_json(data: bytes):
    def pairs(items):
        d: Dict[str, Any] = {}
        for k, v in items:
            if k in d:
                raise ValueError(f"duplicate key {k!r}")
            d[k] = v
        return d

    def bad_constant(name):
        raise ValueError(f"{name} is not allowed")
    return json.loads(data.decode("utf-8"), object_pairs_hook=pairs, parse_constant=bad_constant)


def _json_bytes(obj) -> bytes:
    return (json.dumps(json.loads(canonical(obj)), indent=1, sort_keys=True) + "\n").encode("utf-8")


def _is_link(path: str) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    attrs = getattr(st, "st_file_attributes", 0)
    return stat.S_ISLNK(st.st_mode) or bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _within(path: str, root: str) -> bool:
    path, root = os.path.normcase(os.path.realpath(path)), os.path.normcase(os.path.realpath(root))
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _read_regular(path: str, limit: int) -> bytes:
    """Read a regular, non-link file of at most ``limit`` bytes; raise ValueError otherwise."""
    if _is_link(path):
        raise ValueError("is a link")
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("is not a regular file")
    if st.st_size > limit:
        raise ValueError(f"is larger than {limit} bytes")
    with open(path, "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"is larger than {limit} bytes")
    return data


def _scan_bundle(root: str, expected: set) -> List[Dict[str, str]]:
    """Every file in the bundle must be listed, and nothing in it may be a link."""
    problems, seen = [], set()
    for d, dirs, files in os.walk(root, followlinks=False):
        for name in sorted(dirs):
            if _is_link(os.path.join(d, name)):
                rel = os.path.relpath(os.path.join(d, name), root).replace(os.sep, "/")
                problems.append(_p("UNSAFE_PATH", "a folder in the bundle is a link", rel))
        dirs[:] = [x for x in dirs if not _is_link(os.path.join(d, x))]
        for name in files:
            full = os.path.join(d, name)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if _is_link(full):
                problems.append(_p("UNSAFE_PATH", "a file in the bundle is a link", rel))
            elif rel not in expected:
                problems.append(_p("UNLISTED_FILE", "the file is not listed in the manifest (only listed files are "
                                   "accepted)", rel))
            seen.add(rel)
    for rel in sorted(expected - seen):
        problems.append(_p("MISSING_FILE", "listed in the manifest but not present", rel))
    return problems


def _check_state_dir(state_dir: str) -> str:
    state_dir = os.path.abspath(state_dir)
    for rel in PROTECTED_STATE:
        if _within(state_dir, os.path.join(APP_ROOT, rel)):
            raise Refusal("STATE_UNSAFE", f"the state folder may not be inside {rel}/")
    if _within(APP_ROOT, state_dir):
        raise Refusal("STATE_UNSAFE", "the state folder may not contain the application")
    return state_dir


# ===================================================================================== archive parsing
def _unit(t: int) -> Optional[int]:
    """Milliseconds -> 1, microseconds -> 1000; anything else is ambiguous."""
    if 10 ** 12 <= t < 10 ** 13:
        return 1
    if 10 ** 15 <= t < 10 ** 16:
        return 1000
    return None


def parse_archive(data: bytes, symbol: str, day: date, now_ms: int,
                  retrieved_ms: int) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, str]]]:
    """Parse one daily archive into (record, problems). The record holds the RL1 row and a sidecar of the
    publisher's other fields, kept as published."""
    rel = f"{symbol}/{symbol}-1d-{day.isoformat()}.zip"
    member = f"{symbol}-1d-{day.isoformat()}.csv"
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
        infos = zf.infolist()
        if len(infos) != 1:
            return None, [_p("ARCHIVE_MALFORMED", f"expected exactly one member, found {len(infos)}", rel)]
        info = infos[0]
        if info.filename != member or info.is_dir():
            return None, [_p("ARCHIVE_MALFORMED", f"the member must be {member!r}, not {info.filename!r}", rel)]
        if info.flag_bits & 0x1:
            return None, [_p("ARCHIVE_MALFORMED", "the member is encrypted", rel)]
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            return None, [_p("ARCHIVE_MALFORMED", "unsupported compression", rel)]
        if info.file_size > MAX_MEMBER_BYTES:
            return None, [_p("ARCHIVE_MALFORMED", f"the member is larger than {MAX_MEMBER_BYTES} bytes", rel)]
        with zf.open(info) as f:
            raw = f.read(MAX_MEMBER_BYTES + 1)
        if len(raw) != info.file_size:
            return None, [_p("ARCHIVE_MALFORMED", "the member size does not match its header", rel)]
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, ValueError, EOFError, NotImplementedError) as e:
        return None, [_p("ARCHIVE_MALFORMED", f"not a readable zip archive ({e.__class__.__name__})", rel)]
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        return None, [_p("CSV_MALFORMED", "the CSV is not ASCII", rel)]
    lines = text.replace("\r\n", "\n").split("\n")
    if "\r" in text.replace("\r\n", ""):
        return None, [_p("CSV_MALFORMED", "stray carriage return", rel)]
    if lines and lines[-1] == "":
        lines.pop()
    if lines and lines[0] == ARCHIVE_HEADER:
        lines.pop(0)
    if len(lines) != 1:
        return None, [_p("CSV_MALFORMED", f"a daily 1d archive must hold exactly one bar, found {len(lines)} "
                          "data lines (or an unknown header)", rel)]
    f = lines[0].split(",")
    if len(f) != 12:
        return None, [_p("CSV_MALFORMED", f"expected 12 fields, found {len(f)}", rel)]
    if not (INT_RE.fullmatch(f[0]) and INT_RE.fullmatch(f[6]) and INT_RE.fullmatch(f[8])):
        return None, [_p("CSV_MALFORMED", "open time, close time and trade count must be integers", rel)]
    if not all(DECIMAL_RE.fullmatch(f[i]) for i in (1, 2, 3, 4, 5, 7, 9, 10)):
        return None, [_p("CSV_MALFORMED", "prices and volumes must be plain non-negative decimals", rel)]
    t_open, t_close = int(f[0]), int(f[6])
    u_open, u_close = _unit(t_open), _unit(t_close)
    if u_open is None or u_open != u_close:
        return None, [_p("TIMESTAMP_UNIT_AMBIGUOUS", "timestamps are neither both milliseconds nor both "
                         "microseconds", rel)]
    if t_open % u_open or t_close != t_open + DAY_MS * u_open - 1:
        return None, [_p("MISALIGNED", "the close time is not one interval after the open time", rel)]
    open_ms = t_open // u_open
    day_ms = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp()) * 1000
    if open_ms != day_ms:
        return None, [_p("MISALIGNED", f"the bar opens at {open_ms}, not at the file's date {day.isoformat()} "
                         "00:00 UTC", rel)]
    o, h, lo, c, v, qv, tb, tq = (float(f[i]) for i in (1, 2, 3, 4, 5, 7, 9, 10))
    if not all(math.isfinite(x) for x in (o, h, lo, c, v, qv, tb, tq)):
        return None, [_p("CSV_MALFORMED", "a value is not finite", rel)]
    if tb > v or tq > qv:
        return None, [_p("CSV_MALFORMED", "taker-buy volume exceeds total volume", rel)]
    row = {"created_at": open_ms, "open": o, "high": h, "low": lo, "close": c, "volume": v}
    try:
        RD.validate_rows([row], DAY_MS, now_ms)
    except RD.IncompleteBar:
        return None, [_p("INCOMPLETE_BAR", "the bar is not complete at the current time", rel)]
    except RD.DatasetError as e:
        return None, [_p("CSV_MALFORMED", str(e), rel)]
    if open_ms + DAY_MS > retrieved_ms:
        return None, [_p("INCOMPLETE_BAR", "the bar closes after the declared retrieval time", rel)]
    sidecar = {"quote_volume": f[7], "count": int(f[8]), "taker_buy_volume": f[9], "taker_buy_quote_volume": f[10],
               "ignore": f[11], "as_published": {"open": f[1], "high": f[2], "low": f[3], "close": f[4],
                                                 "volume": f[5]}}
    return {"row": row, "sidecar": sidecar, "timestamp_unit": "us" if u_open == 1000 else "ms",
            "member": member}, []


def _parse_checksum(data: bytes, archive_name: str, rel: str) -> Tuple[Optional[str], List[Dict[str, str]]]:
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        return None, [_p("CHECKSUM_FILE_MALFORMED", "not ASCII", rel)]
    m = CHECKSUM_RE.fullmatch(text)
    if not m:
        return None, [_p("CHECKSUM_FILE_MALFORMED", "expected one line '<sha256>  <archive name>'", rel)]
    if m.group(2) != archive_name:
        return None, [_p("CHECKSUM_FILE_MALFORMED", f"names {m.group(2)!r}, not {archive_name!r}", rel)]
    return m.group(1).lower(), []


# ===================================================================================== state
class IntakeState:
    def __init__(self, state_dir: Optional[str] = None, lock_timeout: float = 30.0):
        self.dir = _check_state_dir(state_dir or default_state_dir())
        self.journal_path = os.path.join(self.dir, "journal.jsonl")
        self.policy_path = os.path.join(self.dir, "POLICY.json")
        self.lock_path = os.path.join(self.dir, "intake.lock")
        self.lock_timeout = lock_timeout

    # ----- paths
    def raw(self, sha: str) -> str:
        return os.path.join(self.dir, "raw", sha)

    def batch_dir(self, sha: str) -> str:
        return os.path.join(self.dir, "batches", sha)

    def calibration_path(self, sha: str) -> str:
        return os.path.join(self.dir, "calibration", sha + ".json")

    def rejection_path(self, sha: str) -> str:
        return os.path.join(self.dir, "rejections", sha + ".json")

    def access_path(self, sha: str) -> str:
        return os.path.join(self.dir, "access", sha + ".json")

    # ----- journal (RL0's chain scheme)
    def journal(self) -> List[Dict[str, Any]]:
        if not os.path.lexists(self.journal_path):
            return []
        with open(self.journal_path, "rb") as f:
            lines = f.read().decode("utf-8").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        out, prev = [], GENESIS
        for i, line in enumerate(lines, 1):
            try:
                e = json.loads(line)
            except ValueError:
                raise Refusal("STATE_INTEGRITY", f"journal line {i} is not JSON")
            if not isinstance(e, dict) or e.get("prev_sha256") != prev:
                raise Refusal("STATE_INTEGRITY", f"journal line {i}: chain broken")
            prev = digest_line(line)
            out.append(e)
        return out

    def _append(self, event: str, now: datetime, **data) -> None:
        events = self.journal()
        head = GENESIS
        if events:
            with open(self.journal_path, "rb") as f:
                head = digest_line(f.read().decode("utf-8").rstrip("\n").split("\n")[-1])
        line = canonical({"event": event, "time": iso(now), "policy_sha256": policy_sha256(), **data,
                          "prev_sha256": head})
        os.makedirs(self.dir, exist_ok=True)
        with open(self.journal_path, "ab") as f:
            f.write((line + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())

    # ----- write-once helpers
    def _put(self, path: str, data: bytes) -> None:
        """Write once; an existing identical file (an interrupted earlier attempt) is reused, a different one is a
        conflict."""
        try:
            write_once_bytes(path, data)
        except OutputExists:
            with open(path, "rb") as f:
                if f.read() != data:
                    raise Refusal("STATE_INTEGRITY", f"{os.path.relpath(path, self.dir)} exists with different "
                                  "content; it is never overwritten")

    def _put_raw(self, data: bytes) -> str:
        sha = sha256_bytes(data)
        self._put(self.raw(sha), data)
        return sha

    def _pin_policy(self) -> None:
        data = _json_bytes({"policy": POLICY, "policy_sha256": policy_sha256()})
        if os.path.lexists(self.policy_path):
            self._check_policy()
        else:
            self._put(self.policy_path, data)

    def _check_policy(self) -> None:
        if not os.path.lexists(self.policy_path):
            if self.journal():
                raise Refusal("STATE_INTEGRITY", "POLICY.json is missing")
            return
        try:
            with open(self.policy_path, "rb") as f:
                pinned = json.loads(f.read().decode("utf-8"))
        except (OSError, ValueError):
            raise Refusal("STATE_INTEGRITY", "POLICY.json is unreadable")
        if pinned.get("policy_sha256") != policy_sha256() or sha256_bytes(canonical(pinned.get("policy")).encode()) \
                != policy_sha256():
            raise Refusal("POLICY_CHANGED", "the pinned policy differs from this code's policy; the approved setup "
                          "is immutable for this state (use a new state folder after a new approval)")

    # ----- ledger: everything accepted so far, re-checked
    def ledger(self, full: bool = False) -> Dict[str, Any]:
        """Replay the journal and re-check every accepted artifact. ``full`` also re-hashes every raw file and
        re-derives every segment from its archives. Raises Refusal on any integrity problem."""
        self._check_policy()
        events = self.journal()
        series: Dict[Tuple[str, str], Dict[str, Any]] = {}
        days: Dict[Tuple[str, str, str], str] = {}
        batches, rejections, calibration, holdout_access = {}, 0, None, None
        for n, e in enumerate(events, 1):
            if e.get("policy_sha256") != policy_sha256():
                raise Refusal("POLICY_CHANGED", f"journal line {n} was written under another policy")
            kind = e.get("event")
            if kind == "BATCH_ACCEPTED":
                res = self._read_result(e)
                batches[e["batch_sha256"]] = res
                for sym, seg in sorted(res["segments"].items()):
                    key = (res["role"], sym)
                    s = series.setdefault(key, {"segments": [], "first": seg["first_date"], "bars": 0})
                    s["segments"].append(seg["csv_sha256"])
                    s["last"], s["bars"] = seg["last_date"], s["bars"] + seg["rows"]
                for fr in res["files"]:
                    days[(res["role"], fr["symbol"], fr["date"])] = fr["archive_sha256"]
                if full:
                    self._full_check(res)
            elif kind == "CALIBRATION_PINNED":
                if calibration is not None:
                    raise Refusal("STATE_INTEGRITY", "more than one calibration pin")
                calibration = self._read_calibration(e, full)
            elif kind == "HOLDOUT_OPENED":
                if holdout_access is not None:
                    raise Refusal("STATE_INTEGRITY", "the holdout was opened more than once")
                holdout_access = self._read_access(e)
            elif kind in ("BATCH_REJECTED", "CALIBRATION_REJECTED"):
                path = self.rejection_path(e.get("rejection_sha256", ""))
                if not os.path.lexists(path) or sha256_bytes(_read_regular(path, MAX_MANIFEST_BYTES)) != \
                        e["rejection_sha256"]:
                    raise Refusal("STATE_INTEGRITY", f"rejection record {e.get('rejection_sha256')} is missing or "
                                  "changed")
                rejections += 1
            else:
                raise Refusal("STATE_INTEGRITY", f"journal line {n}: unknown event {kind!r}")
        for s in series.values():
            s["fingerprint"] = sha256_bytes(canonical({"policy_sha256": policy_sha256(),
                                                       "segments": s["segments"]}).encode())
        notes = []
        bdir = os.path.join(self.dir, "batches")
        for name in sorted(os.listdir(bdir)) if os.path.isdir(bdir) else []:
            if name not in batches:
                notes.append(f"batches/{name}: written by an interrupted import (no journal line); it is reused "
                             "only if the same bundle is imported again")
        return {"events": events, "series": series, "days": days, "batches": batches, "rejections": rejections,
                "calibration": calibration, "holdout_access": holdout_access, "notes": notes}

    def _read_access(self, e: Dict[str, Any]) -> Dict[str, Any]:
        sha = e.get("access_sha256", "")
        try:
            raw = _read_regular(self.access_path(sha), MAX_CALIBRATION_BYTES)
            if sha256_bytes(raw) != sha:
                raise ValueError("record hash")
            rec = json.loads(raw.decode("utf-8"))
            if rec.get("plan_sha256") != e.get("plan_sha256"):
                raise ValueError("plan")
        except (OSError, ValueError, AttributeError) as ex:
            raise Refusal("STATE_INTEGRITY", f"holdout access record {sha[:12]}… failed its check ({ex})")
        return {"sha256": sha, "opened_at": e["time"], "record": rec}

    def _read_result(self, e: Dict[str, Any]) -> Dict[str, Any]:
        sha = e.get("batch_sha256", "")
        d = self.batch_dir(sha)
        try:
            raw = _read_regular(os.path.join(d, "result.json"), MAX_MANIFEST_BYTES)
            res = json.loads(raw.decode("utf-8"))
            if sha256_bytes(raw) != e.get("result_sha256") or res.get("batch_sha256") != sha:
                raise ValueError("result hash")
            if sha256_bytes(_read_regular(self.raw(sha), MAX_MANIFEST_BYTES)) != sha:
                raise ValueError("manifest copy")
            for sym, seg in res["segments"].items():
                if sha256_bytes(_read_regular(os.path.join(d, sym + ".csv"), MAX_MANIFEST_BYTES)) != \
                        seg["csv_sha256"]:
                    raise ValueError(f"segment {sym}")
            for fr in res["files"]:
                for k in ("archive_sha256", "checksum_sha256"):
                    if not os.path.isfile(self.raw(fr[k])):
                        raise ValueError(f"raw file {fr[k][:12]}")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as ex:
            raise Refusal("STATE_INTEGRITY", f"accepted batch {sha[:12]}… failed its check ({ex})")
        return res

    def _full_check(self, res: Dict[str, Any]) -> None:
        by_sym: Dict[str, List[Dict[str, Any]]] = {}
        for fr in res["files"]:
            for k in ("archive_sha256", "checksum_sha256"):
                if sha256_bytes(_read_regular(self.raw(fr[k]), MAX_ARCHIVE_BYTES)) != fr[k]:
                    raise Refusal("STATE_INTEGRITY", f"raw file {fr[k][:12]}… changed")
            rec, problems = parse_archive(_read_regular(self.raw(fr["archive_sha256"]), MAX_ARCHIVE_BYTES),
                                          fr["symbol"], date.fromisoformat(fr["date"]), 2 ** 62, 2 ** 62)
            if problems:
                raise Refusal("STATE_INTEGRITY", f"stored archive for {fr['symbol']} {fr['date']} no longer parses")
            by_sym.setdefault(fr["symbol"], []).append(rec["row"])
        for sym, rows in by_sym.items():
            if sha256_bytes(RD.rows_to_csv(rows)) != res["segments"][sym]["csv_sha256"]:
                raise Refusal("STATE_INTEGRITY", f"segment {sym} of batch {res['batch_sha256'][:12]}… does not "
                              "re-derive from its archives")

    def _read_calibration(self, e: Dict[str, Any], full: bool) -> Dict[str, Any]:
        sha = e.get("calibration_sha256", "")
        try:
            raw = _read_regular(self.calibration_path(sha), MAX_CALIBRATION_BYTES)
            if sha256_bytes(raw) != sha:
                raise ValueError("record hash")
            rec = json.loads(raw.decode("utf-8"))
            for ev in e.get("evidence", []):
                path = self.raw(ev)
                if not os.path.isfile(path) or (full and sha256_bytes(_read_regular(path, MAX_EVIDENCE_BYTES)) != ev):
                    raise ValueError(f"evidence {ev[:12]}")
        except (OSError, ValueError) as ex:
            raise Refusal("STATE_INTEGRITY", f"pinned calibration {sha[:12]}… failed its check ({ex})")
        return {"sha256": sha, "pinned_at": e["time"], "record": rec}

    def _marks(self) -> Tuple[Optional[str], Optional[str]]:
        """SHA-256 of the journal and the pinned policy (None if absent). Every change to the ledger appends to the
        journal, so equal marks mean the ledger has not changed."""
        out = []
        for path in (self.journal_path, self.policy_path):
            try:
                with open(path, "rb") as f:
                    out.append(sha256_bytes(f.read()))
            except OSError:
                out.append(None)
        return out[0], out[1]

    # ----- reading accepted data (one role at a time; HOLDOUT stays sealed)
    def reader(self, holdout_access: Optional[str] = None) -> "SeriesReader":
        """A reader for the series reads of one command: the ledger is verified once, here. ``holdout_access`` (the
        paper-test evaluator only) is the SHA-256 of the access record the holdout was opened with."""
        return SeriesReader(self, holdout_access)

    # ----- the once-only HOLDOUT opening (the paper-test evaluator only, after its gates)
    def open_holdout(self, record: bytes, now: datetime) -> Dict[str, Any]:
        """Open the HOLDOUT once, for one registered paper plan. The caller (``core.paper_access.evaluate``) has
        already checked the registration, the anchor, the typed approval and every gate; this re-checks what the
        intake itself can see and records the opening. The same record again is a no-op (an interrupted evaluation
        retried); any other record is refused: the holdout is never served to a second plan."""
        sha = sha256_bytes(record)
        with held_lock(self.lock_path, self.lock_timeout):
            led = self.ledger()
            opened = led["holdout_access"]
            if opened is not None:
                if opened["sha256"] == sha:
                    return {"status": "ALREADY_OPENED", "access_sha256": sha, "opened_at": opened["opened_at"]}
                raise Refusal("HOLDOUT_REUSED", f"the holdout was already opened once, for plan "
                              f"{opened['record']['plan_sha256'][:12]}…; it is never served to another plan or "
                              "under another access record")
            try:
                rec = _strict_json(record)
            except (ValueError, UnicodeDecodeError) as e:
                raise Refusal("ACCESS_REFUSED", f"the access record is not strict JSON ({e})")
            code, why = _check_access(rec, led, now)
            if code:
                raise Refusal(code, why)
            self._put(self.access_path(sha), record)
            self._append("HOLDOUT_OPENED", now, access_sha256=sha, plan_sha256=rec["plan_sha256"], mode=rec["mode"],
                         symbols=sorted(rec["symbols"]))
            return {"status": "OPENED", "access_sha256": sha, "opened_at": iso(now)}

    def read_series(self, role: str, symbol: str) -> Dict[str, Any]:
        """The verified RL1-format CSV of one symbol in one role, as a one-off read (verifies the whole ledger first).
        Commands that read many series use one ``reader()`` instead. Roles are never mixed. This one-off read never
        serves HOLDOUT: only the evaluator's reader, under the once-only access record, does."""
        _check_served_role(role)
        return self.reader().read_series(role, symbol)


def _check_served_role(role: str) -> None:
    if role == HOLDOUT:
        raise Refusal("HOLDOUT_SEALED", "holdout bars are not served by the intake; only fingerprints are reported")
    if role not in (EXPLORATION, WARMUP):
        raise Refusal("ROLE_REFUSED", f"role {role!r} is not served")


def due_from(day: date) -> datetime:
    """When ``day`` is due: its bar closes at the next midnight UTC, then the 7-day wait for late publication."""
    d = day + timedelta(days=1 + MISSING_WAIT_DAYS)
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)


def _check_access(rec: Any, led: Dict[str, Any], now: datetime) -> Tuple[Optional[str], str]:
    """The intake's own checks of a HOLDOUT access record. Returns (refusal code, detail) or (None, "")."""
    keys = {"schema", "opened_by", "mode", "plan_sha256", "registration_sha256", "approval_sha256", "anchor_sha256",
            "window", "symbols"}
    if not isinstance(rec, dict) or set(rec) != keys or rec["schema"] != ACCESS_SCHEMA \
            or rec["opened_by"] != HOLDOUT_OPENER:
        return "ACCESS_REFUSED", f"the access record must be {ACCESS_SCHEMA} with exactly the keys {sorted(keys)}, " \
            f"opened by {HOLDOUT_OPENER}"
    if not all(isinstance(rec[k], str) and HEX64_RE.fullmatch(rec[k]) for k in
               ("plan_sha256", "registration_sha256", "approval_sha256", "anchor_sha256")):
        return "ACCESS_REFUSED", "the plan, registration, approval and anchor hashes must be SHA-256 values"
    syms = rec["symbols"]
    if not isinstance(syms, dict) or not syms or not all(
            isinstance(k, str) and SYMBOL_RE.fullmatch(k) and isinstance(v, str) and HEX64_RE.fullmatch(v)
            for k, v in syms.items()):
        return "ACCESS_REFUSED", "symbols must map USDT pairs to their HOLDOUT fingerprints"
    if rec["mode"] == "REAL":
        if not REAL_HOLDOUT_SERVING:
            return "REAL_ACCESS_DISABLED", "a REAL holdout is never served by this code version"
    elif rec["mode"] != "FIXTURE":
        return "ACCESS_REFUSED", "mode must be FIXTURE or REAL"
    elif not all(s.startswith(FIXTURE_SYMBOL_PREFIX) for s in syms):
        return "ACCESS_REFUSED", f"a FIXTURE access record may list only fixture ({FIXTURE_SYMBOL_PREFIX}…) symbols"
    w = rec["window"]
    try:
        if not isinstance(w, dict) or set(w) != {"first", "last"}:
            raise ValueError
        first, last = date.fromisoformat(w["first"]), date.fromisoformat(w["last"])
    except (TypeError, ValueError):
        return "ACCESS_REFUSED", "window must be exactly {first, last} dates"
    if first != HOLDOUT_FIRST or last < first:
        return "ACCESS_REFUSED", f"the window must start on {HOLDOUT_FIRST.isoformat()} and not end before it"
    if now < HOLDOUT_FROM_DT or now < due_from(last):
        return "NOT_YET_ELIGIBLE", f"the holdout window ending {last.isoformat()} is due only from " \
            f"{iso(due_from(last))} (its last bar plus the {MISSING_WAIT_DAYS}-day wait)"
    if led["calibration"] is None:
        return "ACCESS_REFUSED", "no calibration is pinned"
    for s, fp in sorted(syms.items()):
        got = led["series"].get((HOLDOUT, s))
        if got is None or got["fingerprint"] != fp:
            return "INPUT_MISMATCH", f"{s}: the HOLDOUT series differs from the access record"
    return None, ""


class SeriesReader:
    """Series reads for one command, against one verified ledger snapshot.

    - The ledger is verified once when the reader is made (the same check as ``ledger()``), with the journal and
      policy hashed before and after, so a change during that check is refused.
    - Each read refuses if the journal or policy changed since then (an import or pin during the command), re-hashes
      every segment it consumes against the verified ledger, checks the series' raw files are still present, and
      re-derives the series fingerprint and bar count from what it actually read.
    - ``confirm()`` re-verifies the whole ledger at the end of the command, before anything is written from the
      reads, and closes the reader. The reader is never cached or shared: it lives only inside one command.

    - HOLDOUT is served only by a reader made with the hash of the access record the holdout was opened with
      (``open_holdout``), only for the series that record lists, only with the fingerprint it pins and only the
      bars inside its window. Every other reader refuses HOLDOUT before reading anything.

    Full verification (``ledger(full=True)``, ``verify``) is unchanged."""

    def __init__(self, state: IntakeState, holdout_access: Optional[str] = None):
        self.state = state
        marks = state._marks()
        self.ledger = state.ledger()
        if state._marks() != marks:
            raise Refusal("STATE_CHANGED", "the intake ledger changed while it was being verified; rerun the command")
        self._holdout = None
        if holdout_access is not None:
            opened = self.ledger["holdout_access"]
            if opened is None or opened["sha256"] != holdout_access:
                raise Refusal("HOLDOUT_SEALED", "the holdout is served only under the access record it was opened "
                              "with")
            self._holdout = opened["record"]
        self._marks, self._closed, self.reads = marks, False, 0
        self._files: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for bsha, res in self.ledger["batches"].items():
            for fr in res["files"]:
                self._files.setdefault((bsha, fr["symbol"]), []).append(fr)

    def _check_unchanged(self) -> None:
        if self._closed:
            raise Refusal("SNAPSHOT_CLOSED", "this reader was confirmed and closed; a new command needs a new reader")
        if self.state._marks() != self._marks:
            raise Refusal("STATE_CHANGED", "the intake journal or policy changed during this command (an import or "
                          "pin ran meanwhile); nothing read in this command is used; rerun it")

    def read_series(self, role: str, symbol: str) -> Dict[str, Any]:
        if role != HOLDOUT or self._holdout is None or symbol not in self._holdout["symbols"]:
            _check_served_role(role)
        self._check_unchanged()
        s = self.ledger["series"].get((role, symbol))
        if s is None:
            raise Refusal("NOT_FOUND", f"no {role} bars for {symbol}")
        rows: List[Dict[str, Any]] = []
        used: List[str] = []
        for bsha, res in self.ledger["batches"].items():
            if res["role"] != role or symbol not in res["segments"]:
                continue
            seg = res["segments"][symbol]
            try:
                data = _read_regular(os.path.join(self.state.batch_dir(bsha), symbol + ".csv"), MAX_MANIFEST_BYTES)
            except (OSError, ValueError) as ex:
                raise Refusal("STATE_INTEGRITY", f"segment {symbol} of batch {bsha[:12]}… is missing or unreadable "
                              f"({ex})")
            if sha256_bytes(data) != seg["csv_sha256"]:
                raise Refusal("STATE_INTEGRITY", f"segment {symbol} of batch {bsha[:12]}… changed after the ledger was "
                              "verified")
            for fr in self._files.get((bsha, symbol), ()):
                for k in ("archive_sha256", "checksum_sha256"):
                    if not os.path.isfile(self.state.raw(fr[k])):
                        raise Refusal("STATE_INTEGRITY", f"raw file {fr[k][:12]}… of {symbol} {fr['date']} is missing")
            seg_rows = RD.csv_to_rows(data)
            if len(seg_rows) != seg["rows"]:
                raise Refusal("STATE_INTEGRITY", f"segment {symbol} of batch {bsha[:12]}… has {len(seg_rows)} rows, "
                              f"not the recorded {seg['rows']}")
            rows += seg_rows
            used.append(seg["csv_sha256"])
        fp = sha256_bytes(canonical({"policy_sha256": policy_sha256(), "segments": used}).encode())
        if used != s["segments"] or fp != s["fingerprint"] or len(rows) != s["bars"]:
            raise Refusal("STATE_INTEGRITY", f"{role} {symbol}: the segments read do not match the ledger's series")
        rows.sort(key=lambda r: r["created_at"])
        purpose = "development and calibration only" if role == EXPLORATION else "warm-up screens and lookbacks only"
        if role == HOLDOUT:
            if fp != self._holdout["symbols"][symbol]:
                raise Refusal("INPUT_MISMATCH", f"{symbol}: the HOLDOUT series changed since the holdout was opened")
            lo, hi = (date.fromisoformat(self._holdout["window"][k]) for k in ("first", "last"))
            lo_ms = int(datetime(lo.year, lo.month, lo.day, tzinfo=timezone.utc).timestamp()) * 1000
            hi_ms = int(datetime(hi.year, hi.month, hi.day, tzinfo=timezone.utc).timestamp()) * 1000
            rows = [r for r in rows if lo_ms <= r["created_at"] <= hi_ms]       # nothing after the window
            purpose = f"the single paper-test evaluation of plan {self._holdout['plan_sha256']}"
        data = RD.rows_to_csv(rows)
        self._check_unchanged()
        self.reads += 1
        return {"role": role, "symbol": symbol, "csv": data, "rows": len(rows), "fingerprint": fp,
                "purpose": purpose}

    def confirm(self) -> None:
        """End of the command's reads: re-verify the whole ledger and the marks, then close the reader."""
        self._check_unchanged()
        self.state.ledger()
        self._check_unchanged()
        self._closed = True


# ===================================================================================== bundle evaluation
def _load_manifest(bundle: str) -> Tuple[Optional[bytes], Optional[Dict[str, Any]], List[Dict[str, str]]]:
    path = os.path.join(bundle, MANIFEST_NAME)
    try:
        data = _read_regular(path, MAX_MANIFEST_BYTES)
    except (OSError, ValueError) as e:
        return None, None, [_p("MANIFEST_UNREADABLE", f"{MANIFEST_NAME} {e}", MANIFEST_NAME)]
    try:
        m = _strict_json(data)
    except (ValueError, UnicodeDecodeError) as e:
        return data, None, [_p("MANIFEST_SCHEMA", f"not strict JSON ({e})", MANIFEST_NAME)]
    return data, m, []


def _check_manifest(m: Any, now: datetime) -> Tuple[List[Dict[str, str]], Optional[datetime], bool]:
    """(problems, retrieval time, fatal). Fatal problems stop the check before any file is read."""
    P = []
    keys = {"schema", "source", "market", "quote", "interval", "requested_role", "retrieved_at", "retrieved_by",
            "retrieval_method", "archive_base_url", "operator_statement", "files"}
    if not isinstance(m, dict) or set(m) != keys:
        got = sorted(m) if isinstance(m, dict) else type(m).__name__
        return [_p("MANIFEST_SCHEMA", f"the manifest must have exactly the keys {sorted(keys)}; got {got}",
                   MANIFEST_NAME)], None, True
    expect = {"schema": MANIFEST_SCHEMA, "source": SOURCE_ID, "market": "spot", "quote": "USDT", "interval": "1d",
              "retrieval_method": "manual_download", "operator_statement": OPERATOR_STATEMENT}
    for k, v in expect.items():
        if m[k] != v:
            P.append(_p("MANIFEST_SCHEMA", f"{k} must be {v!r}", MANIFEST_NAME))
    if m["requested_role"] == CONSUMED:
        P.append(_p("ROLE_CONSUMED", "CONSUMED data (2025-01-01 to 2026-12-31) is never imported", MANIFEST_NAME))
    elif m["requested_role"] not in IMPORTABLE_ROLES:
        P.append(_p("MANIFEST_SCHEMA", f"requested_role must be one of {list(IMPORTABLE_ROLES)}", MANIFEST_NAME))
    if not isinstance(m["retrieved_by"], str) or not m["retrieved_by"].strip() or len(m["retrieved_by"]) > 200:
        P.append(_p("MANIFEST_SCHEMA", "retrieved_by must name who downloaded the files", MANIFEST_NAME))
    if not isinstance(m["archive_base_url"], str) or not m["archive_base_url"].startswith(
            "https://data.binance.vision/"):
        P.append(_p("MANIFEST_SCHEMA", "archive_base_url (provenance only; never fetched) must be the public "
                    "archive's https://data.binance.vision/ address", MANIFEST_NAME))
    retrieved = parse_iso(m["retrieved_at"]) if isinstance(m["retrieved_at"], str) else None
    if retrieved is None:
        P.append(_p("MANIFEST_SCHEMA", "retrieved_at must be an ISO time with a time zone", MANIFEST_NAME))
    elif retrieved > now:
        P.append(_p("MANIFEST_SCHEMA", "retrieved_at is in the future", MANIFEST_NAME))
        retrieved = None
    if not isinstance(m["files"], list) or not m["files"] or len(m["files"]) > MAX_FILES:
        P.append(_p("MANIFEST_SCHEMA", f"files must be a list of 1 to {MAX_FILES} entries", MANIFEST_NAME))
        return P, retrieved, True
    return P, retrieved, False


def evaluate_bundle(bundle: str, state: IntakeState, now: datetime,
                    led: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Check a bundle against the policy and the accepted state. Writes nothing."""
    bundle = os.path.abspath(bundle)
    out: Dict[str, Any] = {"bundle_sha256": None, "role": None, "problems": [], "files": [], "segments": {},
                           "segment_bytes": {}, "raw": {}}
    if _is_link(bundle) or not os.path.isdir(bundle):
        out["problems"] = [_p("UNSAFE_PATH", "the bundle must be a real folder, not a link")]
        return out
    if _within(bundle, state.dir) or _within(state.dir, bundle):
        out["problems"] = [_p("UNSAFE_PATH", "the bundle and the state folder may not contain each other")]
        return out
    led = led if led is not None else state.ledger()
    data, m, P = _load_manifest(bundle)
    if data is not None:
        out["bundle_sha256"] = sha256_bytes(data)
        out["raw"][out["bundle_sha256"]] = data
    if m is None:
        out["problems"] = _sorted(P)
        return out
    MP, retrieved, fatal = _check_manifest(m, now)
    P += MP
    if fatal:
        out["problems"] = _sorted(P)
        return out
    role = m["requested_role"] if m["requested_role"] in IMPORTABLE_ROLES + (CONSUMED,) else None
    out["role"] = role
    entry_keys = {"symbol", "date", "archive", "checksum", "sha256"}
    entries, seen_day, seen_path, listed = [], set(), set(), {MANIFEST_NAME}
    for i, fe in enumerate(m["files"]):
        tag = f"files[{i}]"
        if not isinstance(fe, dict) or set(fe) != entry_keys or not all(isinstance(fe[k], str) for k in entry_keys):
            P.append(_p("MANIFEST_SCHEMA", f"{tag} must have exactly the string keys {sorted(entry_keys)}",
                        MANIFEST_NAME))
            continue
        a = fe["archive"]
        mt = ARCHIVE_PATH_RE.fullmatch(a)
        if not mt:
            P.append(_p("UNSAFE_PATH", f"{tag}: archive path must be '<SYMBOL>/<SYMBOL>-1d-<YYYY-MM-DD>.zip' "
                        "(relative, forward slashes, no other folders)", a[:200]))
            continue
        listed.add(a)
        if fe["checksum"] != a + ".CHECKSUM":
            P.append(_p("UNSAFE_PATH", f"{tag}: the checksum file must be the archive name plus '.CHECKSUM'", a))
            continue
        listed.add(fe["checksum"])
        if not SYMBOL_RE.fullmatch(fe["symbol"]) or mt.group("sym") != fe["symbol"]:
            P.append(_p("MISALIGNED", f"{tag}: symbol {fe['symbol']!r} must be a USDT pair matching the path", a))
            continue
        try:
            day = date.fromisoformat(fe["date"])
        except ValueError:
            P.append(_p("MISALIGNED", f"{tag}: date {fe['date']!r} is not a calendar date", a))
            continue
        if mt.group("day") != fe["date"]:
            P.append(_p("MISALIGNED", f"{tag}: the date does not match the file name", a))
            continue
        if not HEX64_RE.fullmatch(fe["sha256"]):
            P.append(_p("MANIFEST_SCHEMA", f"{tag}: sha256 must be 64 lower-case hex characters", a))
            continue
        if (fe["symbol"], fe["date"]) in seen_day or a in seen_path:
            P.append(_p("DUPLICATE_ENTRY", f"{tag}: {fe['symbol']} {fe['date']} is listed more than once", a))
            continue
        seen_day.add((fe["symbol"], fe["date"]))
        seen_path.add(a)
        r = role_of(day)
        if r == CONSUMED:
            P.append(_p("ROLE_CONSUMED", f"{fe['date']} is in the consumed window (2025-01-01 to 2026-12-31); never "
                        "imported", a))
            continue
        if role in IMPORTABLE_ROLES and r != role:
            P.append(_p("ROLE_LEAKAGE", f"{fe['date']} belongs to {r}, not to this bundle's {role}", a))
            continue
        entries.append((fe, day))
    P += _scan_bundle(bundle, listed)
    if role in FRESH_ROLES:
        if now < FRESH_FROM_DT:
            P.append(_p("NOT_YET_ELIGIBLE", "fresh data (WARMUP, HOLDOUT) is eligible only from 2027-01-01T00:00Z"))
        if role == HOLDOUT and now < HOLDOUT_FROM_DT:
            P.append(_p("NOT_YET_ELIGIBLE", "HOLDOUT data is eligible only from 2027-05-01T00:00Z"))
        if led["calibration"] is None:
            P.append(_p("CALIBRATION_MISSING", "fresh data needs a pinned calibration (pin-calibration) first"))
        else:
            out["calibration_sha256"] = led["calibration"]["sha256"]
    now_ms = int(now.timestamp() * 1000)
    ret_ms = int(retrieved.timestamp() * 1000) if retrieved is not None else -1
    by_sym: Dict[str, List[Tuple[date, Dict[str, Any]]]] = {}
    for fe, day in sorted(entries, key=lambda x: (x[0]["symbol"], x[1])):
        a = fe["archive"]
        zpath, cpath = os.path.join(bundle, *a.split("/")), os.path.join(bundle, *fe["checksum"].split("/"))
        if not os.path.lexists(zpath) or not os.path.lexists(cpath):
            continue  # reported as MISSING_FILE by the bundle scan
        if not (_within(zpath, bundle) and _within(cpath, bundle)) or _is_link(os.path.dirname(zpath)):
            P.append(_p("UNSAFE_PATH", "resolves outside the bundle", a))
            continue
        try:
            zdata = _read_regular(zpath, MAX_ARCHIVE_BYTES)
            cdata = _read_regular(cpath, MAX_CHECKSUM_BYTES)
        except (OSError, ValueError) as e:
            P.append(_p("UNSAFE_PATH" if "link" in str(e) or "regular" in str(e) else "ARCHIVE_MALFORMED",
                        f"cannot read: {e}", a))
            continue
        zsha = sha256_bytes(zdata)
        published, cp = _parse_checksum(cdata, a.split("/")[-1], fe["checksum"])
        P += cp
        if published is not None and published != zsha:
            P.append(_p("CHECKSUM_MISMATCH", "the archive's SHA-256 differs from its published checksum", a))
            continue
        if fe["sha256"] != zsha:
            P.append(_p("MANIFEST_HASH_MISMATCH", "the archive's SHA-256 differs from the manifest", a))
            continue
        if cp:
            continue
        rec, rp = parse_archive(zdata, fe["symbol"], day, now_ms, ret_ms)
        if rp:
            P += rp
            continue
        prev = led["days"].get((role, fe["symbol"], fe["date"]))
        if prev is not None:
            P.append(_p("OVERLAP" if prev == zsha else "CONFLICT",
                        "this day is already accepted" + ("" if prev == zsha else " with a different archive; "
                                                         "accepted data is never replaced"), a))
            continue
        csha = sha256_bytes(cdata)
        out["raw"][zsha], out["raw"][csha] = zdata, cdata
        rec.update({"symbol": fe["symbol"], "date": fe["date"], "archive_sha256": zsha, "checksum_sha256": csha})
        by_sym.setdefault(fe["symbol"], []).append((day, rec))
    for sym, recs in sorted(by_sym.items()):
        days = [d for d, _ in recs]
        missing = [(days[i] + timedelta(days=1)).isoformat() for i in range(len(days) - 1)
                   if days[i + 1] != days[i] + timedelta(days=1)]
        if missing:
            P.append(_p("GAP", f"{sym}: bars missing after {', '.join(missing[:5])}; gaps are never filled", sym))
            continue
        prior = led["series"].get((role, sym))
        if prior is not None and days[0] != date.fromisoformat(prior["last"]) + timedelta(days=1):
            P.append(_p("GAP", f"{sym}: accepted {role} bars end at {prior['last']}; this bundle must start the day "
                        f"after, not {days[0].isoformat()}", sym))
            continue
        if role == HOLDOUT and prior is None:
            warm = led["series"].get((WARMUP, sym))
            if warm is not None and (warm["last"] != WARMUP_LAST.isoformat() or days[0] != HOLDOUT_FIRST):
                P.append(_p("GAP", f"{sym}: holdout must continue a warm-up that ends on {WARMUP_LAST.isoformat()} and "
                            f"start on {HOLDOUT_FIRST.isoformat()}", sym))
                continue
        rows = [r["row"] for _, r in recs]
        data = RD.rows_to_csv(rows)
        out["segment_bytes"][sym] = data
        out["segments"][sym] = {"csv_sha256": sha256_bytes(data), "rows": len(rows), "first_date": days[0].isoformat(),
                                "last_date": days[-1].isoformat(),
                                "after": prior["last"] if prior is not None else None}
        out["files"] += [{k: r[k] for k in ("symbol", "date", "archive_sha256", "checksum_sha256", "member",
                                            "timestamp_unit", "sidecar")} for _, r in recs]
    out["problems"] = _sorted(P)
    return out


def _result_record(ev: Dict[str, Any], m_bytes: bytes) -> Dict[str, Any]:
    m = json.loads(m_bytes.decode("utf-8"))
    return {"schema": SCHEMA, "kind": "batch_result", "batch_sha256": ev["bundle_sha256"], "role": ev["role"],
            "policy_sha256": policy_sha256(), "calibration_sha256": ev.get("calibration_sha256"),
            "source": {k: m[k] for k in ("source", "market", "quote", "interval", "retrieved_at", "retrieved_by",
                                         "retrieval_method", "archive_base_url")},
            "files": ev["files"], "segments": ev["segments"],
            "evidence": ("development and calibration only" if ev["role"] == EXPLORATION else
                         "warm-up screens and lookbacks only" if ev["role"] == WARMUP else
                         "sealed holdout for the single preregistered paper test; not served by the intake")}


def _reject(state: IntakeState, kind: str, input_sha: Optional[str], role, problems, raw: Dict[str, bytes],
            now: datetime) -> Dict[str, Any]:
    record = {"schema": SCHEMA, "kind": f"{kind}_rejection", "input_sha256": input_sha, "role": role,
              "policy_sha256": policy_sha256(), "problems": problems}
    data = _json_bytes(record)
    rsha = sha256_bytes(data)
    path = state.rejection_path(rsha)
    new = not os.path.lexists(path)
    if new:
        state._pin_policy()
        if input_sha is not None and input_sha in raw:
            state._put_raw(raw[input_sha])  # the rejected manifest is kept for audit; its archives are not
        state._put(path, data)
        state._append("BATCH_REJECTED" if kind == "batch" else "CALIBRATION_REJECTED", now, rejection_sha256=rsha,
                      input_sha256=input_sha, codes=sorted({p["code"] for p in problems}))
    return {"status": "REJECTED", "exit_code": EXIT_REJECTED, "rejection_sha256": rsha,
            "rejection_recorded": "new" if new else "identical rejection already recorded", "input_sha256": input_sha,
            "role": role, "problems": problems}


def preflight(bundle: str, state_dir: Optional[str] = None, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Read-only: what an import of this bundle would do. Writes nothing, not even a rejection record."""
    now = now or utcnow()
    state = IntakeState(state_dir)
    led = state.ledger()
    ev = evaluate_bundle(bundle, state, now, led)
    base = {"command": "preflight", "bundle_sha256": ev["bundle_sha256"], "role": ev["role"],
            "policy_sha256": policy_sha256(), "now": iso(now)}
    if ev["bundle_sha256"] in led["batches"]:
        return {**base, "status": "ALREADY_ACCEPTED", "exit_code": EXIT_OK, "problems": []}
    if ev["problems"]:
        return {**base, "status": "PREFLIGHT_REJECTED", "exit_code": EXIT_REJECTED, "problems": ev["problems"]}
    return {**base, "status": "PREFLIGHT_OK", "exit_code": EXIT_OK, "problems": [],
            "would_accept": {"files": len(ev["files"]), "segments": ev["segments"]}}


def import_bundle(bundle: str, state_dir: Optional[str] = None, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Accept the whole bundle or reject it. Retrying an accepted bundle writes nothing."""
    now = now or utcnow()
    state = IntakeState(state_dir)
    with held_lock(state.lock_path, state.lock_timeout):
        led = state.ledger()
        bundle_abs = os.path.abspath(bundle)
        ev = evaluate_bundle(bundle_abs, state, now, led)
        base = {"command": "import", "bundle_sha256": ev["bundle_sha256"], "role": ev["role"],
                "policy_sha256": policy_sha256(), "now": iso(now)}
        if ev["bundle_sha256"] in led["batches"]:
            res = led["batches"][ev["bundle_sha256"]]
            return {**base, "status": "ALREADY_ACCEPTED", "exit_code": EXIT_OK, "problems": [],
                    "segments": res["segments"]}
        if ev["problems"]:
            return {**base, "command": "import", **_reject(state, "batch", ev["bundle_sha256"], ev["role"],
                                                           ev["problems"], ev["raw"], now)}
        state._pin_policy()
        for data in ev["raw"].values():
            state._put_raw(data)
        d = state.batch_dir(ev["bundle_sha256"])
        for sym, data in sorted(ev["segment_bytes"].items()):
            state._put(os.path.join(d, sym + ".csv"), data)
        result = _json_bytes(_result_record(ev, ev["raw"][ev["bundle_sha256"]]))
        state._put(os.path.join(d, "result.json"), result)
        state._append("BATCH_ACCEPTED", now, batch_sha256=ev["bundle_sha256"], role=ev["role"],
                      result_sha256=sha256_bytes(result), files=len(ev["files"]),
                      segments={s: v["csv_sha256"] for s, v in sorted(ev["segments"].items())})
        return {**base, "status": "ACCEPTED", "exit_code": EXIT_OK, "problems": [], "files": len(ev["files"]),
                "segments": ev["segments"]}


# ===================================================================================== calibration
def _check_calibration(rec: Any, folder: str, now: datetime) -> Tuple[List[Dict[str, str]], Dict[str, bytes]]:
    P: List[Dict[str, str]] = []
    ev_raw: Dict[str, bytes] = {}
    f = CALIBRATION_NAME
    keys = {"schema", "venue", "quote", "fee_basis", "prepared_by", "prepared_at", "components"}
    if not isinstance(rec, dict) or set(rec) != keys:
        return [_p("CALIBRATION_SCHEMA", f"the record must have exactly the keys {sorted(keys)}", f)], ev_raw
    for k, v in (("schema", CALIBRATION_SCHEMA), ("venue", "binance_spot"), ("quote", "USDT"),
                 ("fee_basis", "regular_tier")):
        if rec[k] != v:
            P.append(_p("CALIBRATION_SCHEMA", f"{k} must be {v!r}", f))
    prepared = parse_iso(rec["prepared_at"]) if isinstance(rec["prepared_at"], str) else None
    if prepared is None or prepared > now:
        P.append(_p("CALIBRATION_SCHEMA", "prepared_at must be a past ISO time with a time zone", f))
    if not isinstance(rec["prepared_by"], str) or not rec["prepared_by"].strip():
        P.append(_p("CALIBRATION_SCHEMA", "prepared_by must be named", f))
    comps = rec["components"]
    if not isinstance(comps, dict) or set(comps) != set(CALIBRATION_COMPONENTS):
        return P + [_p("CALIBRATION_SCHEMA", f"components must be exactly {list(CALIBRATION_COMPONENTS)}", f)], ev_raw
    expected = {CALIBRATION_NAME}
    for name in CALIBRATION_COMPONENTS:
        c = comps[name]
        ckeys = {"status", "model", "parameters", "unit", "source", "as_of", "evidence"} | (
            {"data_role", "data_window"} if name != "fee" else set())
        tag = f"components.{name}"
        if not isinstance(c, dict) or set(c) != ckeys:
            P.append(_p("CALIBRATION_SCHEMA", f"{tag} must have exactly the keys {sorted(ckeys)}", f))
            continue
        if c["status"] != "CALIBRATED":
            P.append(_p("CALIBRATION_NOT_CALIBRATED", f"{tag} has status {c['status']!r}; only CALIBRATED values "
                        "backed by evidence are accepted (assumptions are never finalised here)", f))
        for k in ("model", "unit", "source"):
            if not isinstance(c[k], str) or not c[k].strip():
                P.append(_p("CALIBRATION_SCHEMA", f"{tag}.{k} must be a non-empty string", f))
        params = c["parameters"]
        if not isinstance(params, dict) or not params or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
                for v in params.values()):
            P.append(_p("CALIBRATION_SCHEMA", f"{tag}.parameters must be explicit positive finite numbers", f))
        try:
            as_of = date.fromisoformat(c["as_of"])
            if prepared is not None and as_of > prepared.date():
                P.append(_p("CALIBRATION_SCHEMA", f"{tag}.as_of is after prepared_at", f))
        except (TypeError, ValueError):
            P.append(_p("CALIBRATION_SCHEMA", f"{tag}.as_of must be a date", f))
        if name != "fee":
            if c["data_role"] != EXPLORATION:
                P.append(_p("CALIBRATION_DATA_ROLE", f"{tag} must be calibrated on EXPLORATION data only", f))
            w = c["data_window"]
            try:
                ws, we = (date.fromisoformat(x) for x in w)
                if not (ws <= we <= EXPLORATION_LAST) or len(w) != 2:
                    raise ValueError
            except (TypeError, ValueError):
                P.append(_p("CALIBRATION_DATA_ROLE", f"{tag}.data_window must be [start, end] with end on or before "
                            f"{EXPLORATION_LAST.isoformat()}", f))
        evs = c["evidence"]
        if not isinstance(evs, list) or not evs:
            P.append(_p("CALIBRATION_EVIDENCE", f"{tag} needs at least one evidence file", f))
            continue
        for j, e in enumerate(evs):
            if not isinstance(e, dict) or set(e) != {"path", "sha256"} or not isinstance(e["path"], str) \
                    or not isinstance(e["sha256"], str) or not HEX64_RE.fullmatch(e["sha256"]):
                P.append(_p("CALIBRATION_EVIDENCE", f"{tag}.evidence[{j}] must be {{path, sha256}}", f))
                continue
            if not EVIDENCE_PATH_RE.fullmatch(e["path"]) or ".." in e["path"].split("/") \
                    or e["path"] == CALIBRATION_NAME:
                P.append(_p("UNSAFE_PATH", f"{tag}.evidence[{j}]: unsafe path", e["path"][:200]))
                continue
            expected.add(e["path"])
            full = os.path.join(folder, *e["path"].split("/"))
            try:
                data = _read_regular(full, MAX_EVIDENCE_BYTES)
            except (OSError, ValueError) as ex:
                P.append(_p("CALIBRATION_EVIDENCE", f"cannot read: {ex}", e["path"]))
                continue
            if not _within(full, folder) or sha256_bytes(data) != e["sha256"]:
                P.append(_p("CALIBRATION_EVIDENCE", "the evidence file's SHA-256 does not match", e["path"]))
                continue
            ev_raw[e["sha256"]] = data
    P += [p for p in _scan_bundle(folder, expected) if p["code"] != "MISSING_FILE"]
    return P, ev_raw


def pin_calibration(folder: str, state_dir: Optional[str] = None, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Pin the one calibration record that fresh data will be evaluated with. Written once; an identical retry is a
    no-op and a different record is rejected."""
    now = now or utcnow()
    state = IntakeState(state_dir)
    folder = os.path.abspath(folder)
    with held_lock(state.lock_path, state.lock_timeout):
        led = state.ledger()
        base = {"command": "pin-calibration", "policy_sha256": policy_sha256(), "now": iso(now)}
        P: List[Dict[str, str]] = []
        raw, rec, csha = b"", None, None
        if _is_link(folder) or not os.path.isdir(folder) or _within(folder, state.dir) or _within(state.dir, folder):
            P.append(_p("UNSAFE_PATH", "the calibration folder must be a real folder outside the state folder"))
        else:
            try:
                raw = _read_regular(os.path.join(folder, CALIBRATION_NAME), MAX_CALIBRATION_BYTES)
                csha = sha256_bytes(raw)
                rec = _strict_json(raw)
            except (OSError, ValueError, UnicodeDecodeError) as e:
                P.append(_p("CALIBRATION_SCHEMA", f"{CALIBRATION_NAME} unreadable or not strict JSON ({e})",
                            CALIBRATION_NAME))
        pinned = led["calibration"]
        if pinned is not None and csha == pinned["sha256"]:
            return {**base, "status": "ALREADY_PINNED", "exit_code": EXIT_OK, "calibration_sha256": csha,
                    "problems": []}
        ev_raw: Dict[str, bytes] = {}
        if not P:
            cp, ev_raw = _check_calibration(rec, folder, now)
            P += cp
        if pinned is not None:
            P.append(_p("CHANGED_IMMUTABLE_INPUT", f"calibration {pinned['sha256'][:12]}… is already pinned; it is "
                        "never replaced"))
        if now >= HOLDOUT_FROM_DT:
            P.append(_p("CALIBRATION_TOO_LATE", "calibration must be pinned before the holdout starts "
                        "(2027-05-01T00:00Z)"))
        if any(r["role"] in FRESH_ROLES for r in led["batches"].values()):
            P.append(_p("CALIBRATION_TOO_LATE", "fresh data was already accepted"))
        if P:
            return {**base, **_reject(state, "calibration", csha, None, _sorted(P), {csha: raw} if csha else {},
                                      now), "command": "pin-calibration"}
        state._pin_policy()
        for data in ev_raw.values():
            state._put_raw(data)
        state._put(state.calibration_path(csha), raw)
        state._append("CALIBRATION_PINNED", now, calibration_sha256=csha, evidence=sorted(ev_raw))
        return {**base, "status": "PINNED", "exit_code": EXIT_OK, "calibration_sha256": csha,
                "evidence": sorted(ev_raw), "problems": []}


# ===================================================================================== status
def status(state_dir: Optional[str] = None, now: Optional[datetime] = None, full: bool = False) -> Dict[str, Any]:
    now = now or utcnow()
    state = IntakeState(state_dir)
    out: Dict[str, Any] = {"command": "verify" if full else "status", "schema": SCHEMA, "state_dir": state.dir,
                           "policy_sha256": policy_sha256(), "now": iso(now),
                           "eligibility": {"exploration_open": True, "consumed_open": False,
                                           "fresh_data_open": now >= FRESH_FROM_DT,
                                           "holdout_open": now >= HOLDOUT_FROM_DT}}
    try:
        led = state.ledger(full=full)
    except Refusal as r:
        return {**out, "status": "INTEGRITY_FAILURE" if r.code == "STATE_INTEGRITY" else r.code,
                "exit_code": EXIT_REFUSED, "problems": [_p(r.code, r.detail)]}
    roles: Dict[str, Any] = {}
    for (role, sym), s in sorted(led["series"].items()):
        r = roles.setdefault(role, {"symbols": 0, "bars": 0, "first_date": s["first"], "last_date": s["last"],
                                    "series": {}})
        r["symbols"] += 1
        r["bars"] += s["bars"]
        r["first_date"], r["last_date"] = min(r["first_date"], s["first"]), max(r["last_date"], s["last"])
        entry = {"bars": s["bars"], "first_date": s["first"], "last_date": s["last"],
                 "fingerprint": s["fingerprint"]}
        if role == WARMUP:
            entry["warmup_complete"] = s["first"] == FRESH_FIRST.isoformat() and s["last"] == WARMUP_LAST.isoformat() \
                and s["bars"] == WARMUP_BARS
        r["series"][sym] = entry
    last = led["events"][-1] if led["events"] else None
    cal = led["calibration"]
    nxt = []
    if not led["batches"]:
        nxt.append("import EXPLORATION bundles")
    if cal is None:
        nxt.append("pin a CALIBRATED cost calibration before any fresh data")
    if now < FRESH_FROM_DT:
        nxt.append("fresh data is refused until 2027-01-01T00:00Z")
    ha = led["holdout_access"]
    if ha is not None:     # reported only once the holdout has been opened (the key is absent before)
        out["holdout_access"] = {"opened": True, "access_sha256": ha["sha256"], "opened_at": ha["opened_at"],
                                 "plan_sha256": ha["record"]["plan_sha256"], "mode": ha["record"]["mode"]}
    return {**out, "status": "OK" if led["events"] else "EMPTY", "exit_code": EXIT_OK, "problems": [],
            "notes": led["notes"],
            "calibration": {"pinned": cal is not None, "sha256": cal["sha256"] if cal else None,
                            "pinned_at": cal["pinned_at"] if cal else None},
            "batches": {"accepted": len(led["batches"]), "rejected": led["rejections"]},
            "roles": roles,
            "last_event": {k: last[k] for k in ("event", "time") if k in last} if last else None,
            "next": nxt}


def render_markdown(st: Dict[str, Any]) -> str:
    lines = [f"# Market intake status: {st['status']}", "",
             f"- Checked at {st['now']}; policy `{st['policy_sha256'][:16]}…`; state `{st['state_dir']}`."]
    if st["exit_code"] != EXIT_OK:
        lines += [f"- **Refused:** {p['code']}: {p['detail']}" for p in st["problems"]]
        return "\n".join(lines) + "\n"
    e, c, b = st["eligibility"], st["calibration"], st["batches"]
    lines += [f"- Bundles accepted: {b['accepted']}; rejections recorded (bundles and calibrations): "
              f"{b['rejected']}.",
              f"- Calibration: {'pinned `' + c['sha256'][:16] + '…`' if c['pinned'] else 'not pinned'}.",
              f"- Fresh data open: {'yes' if e['fresh_data_open'] else 'no'}; holdout open: "
              f"{'yes' if e['holdout_open'] else 'no'}; consumed window: never."]
    for role in IMPORTABLE_ROLES:
        r = st["roles"].get(role)
        if r:
            extra = ""
            if role == WARMUP:
                extra = f"; {sum(1 for s in r['series'].values() if s['warmup_complete'])} with all 120 warm-up bars"
            lines.append(f"- {role}: {r['symbols']} symbols, {r['bars']} bars, {r['first_date']} to "
                         f"{r['last_date']}{extra}.")
        else:
            lines.append(f"- {role}: none.")
    lines += [f"- Note: {n}" for n in st["notes"]] + [f"- Next: {n}." for n in st["next"]]
    return "\n".join(lines) + "\n"


# ===================================================================================== command line
class _Parser(argparse.ArgumentParser):
    def error(self, message):
        print(json.dumps({"status": "REFUSED", "exit_code": EXIT_REFUSED,
                          "problems": [_p("USAGE", message)]}, indent=1, sort_keys=True))
        sys.exit(EXIT_REFUSED)


def main(argv: Optional[List[str]] = None) -> int:
    ap = _Parser(prog="python -m core.market_intake", description=__doc__.split("\n")[0])
    ap.add_argument("--state-dir", default=None, help="intake state folder (default state/market_intake)")
    sub = ap.add_subparsers(dest="cmd")
    for name, h in (("preflight", "check a bundle; writes nothing"), ("import", "accept or reject a bundle")):
        p = sub.add_parser(name, help=h)
        p.add_argument("--bundle", required=True, help=f"folder holding {MANIFEST_NAME} and the listed files")
    p = sub.add_parser("pin-calibration", help="pin the calibration record (once)")
    p.add_argument("--calibration", required=True, help=f"folder holding {CALIBRATION_NAME} and its evidence")
    p = sub.add_parser("status", help="machine-readable status (read-only)")
    p.add_argument("--format", choices=("json", "md"), default="json")
    sub.add_parser("verify", help="status plus a full re-hash and re-derivation of every accepted file")
    a = ap.parse_args(argv)
    if not a.cmd:
        ap.error("a command is required")
    try:
        if a.cmd == "preflight":
            out = preflight(a.bundle, a.state_dir)
        elif a.cmd == "import":
            out = import_bundle(a.bundle, a.state_dir)
        elif a.cmd == "pin-calibration":
            out = pin_calibration(a.calibration, a.state_dir)
        else:
            out = status(a.state_dir, full=a.cmd == "verify")
            if a.cmd == "status" and a.format == "md":
                sys.stdout.flush()
                sys.stdout.buffer.write(render_markdown(out).encode("utf-8"))  # UTF-8 whatever the console code page
                sys.stdout.flush()
                return out["exit_code"]
    except Refusal as r:
        out = {"command": a.cmd, "status": "REFUSED", "exit_code": EXIT_REFUSED, "problems": [_p(r.code, r.detail)]}
    except StoreBusy as e:
        out = {"command": a.cmd, "status": "REFUSED", "exit_code": EXIT_REFUSED, "problems": [_p("BUSY", str(e))]}
    print(json.dumps(out, indent=1, sort_keys=True))
    return out["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
