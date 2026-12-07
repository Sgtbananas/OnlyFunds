"""Independent, read-only verifier for the two-phase paper workflow (P5A; synthetic fixtures only). Writes nothing.

**What it checks:** one locked, registered, approved and evaluated two-phase plan (``core.paper_access``), against an
**externally supplied** anchor SHA-256. Recorded values are claims to check, never inputs.

**Independence:** it imports neither the two-phase module nor the evaluator, the comparison harness or the RL2
statistics package. It keeps its own copies of the pack's gate defaults, the approval statement, the anchor format,
the missing-day and VOID_DATA rules, and replays the access journal itself. The material numbers are recomputed with
the single-phase verifier's per-pair cost path (``core.paper_verify``) and the synthetic comparison verifier's second
implementation of the decisions, bootstrap, Holm, DSR, power and effective positions (``core.comparison_verifier``).
Only the input contract (``core.paper_contract``: pinned-input checks and the state readers) is shared.

**Two kinds of check** (each result says which):
- ``provenance``: hashes, links, times and records only (journal chain and files, anchor, lock, sources, registration,
  approval, the intake's once-only holdout opening, labels). These prove *what* was recorded and *when*; they do
  not recompute any result. The plan's events must also stand in the journal in the order LOCKED, REGISTERED,
  APPROVED, EVALUATED (by journal line, so equal timestamps prove nothing); otherwise no HOLDOUT file is opened.
- ``recalculation``: the verifier rebuilds the result from the pinned inputs: the WARMUP and HOLDOUT bars read
  straight from the intake's segment files (each re-hashed, the series fingerprints re-derived), the per-pair costs,
  the warm-up screen, G3, the VOID_DATA decision, both arms' series and metrics, the primary test, the secondary
  tests with the cumulative-population DSR, and the independent-positions diagnostic.
- the pinned inputs (``inputs``) are re-derived here too: the verifier replays the intake and calibration journals
  itself and derives the per-pair costs from the pinned calibration record's bytes. It calls none of the shared
  state readers (the intake's or the calibration's ledger, or the input contract's ``check_inputs``).

**Real verification gap (not implemented):** HOLDOUT bars are served only to the evaluator, under the once-only access
record. This verifier reads holdout segments **only** for FIXTURE evaluations whose every pair is a fixture symbol
(``ZZ…``) and whose holdout the intake records as opened for that plan; anything else gets provenance checks only and
``INDEPENDENT_REAL_RECALCULATION_UNAVAILABLE``. A REAL verifier needs a separately approved read path (see
``REAL_GAP``); none is added here.

Command line (manual; read-only):

    python -m core.paper_access_verify --state-dir P verify --plan SHA --expect-anchor-sha256 HEX
        --intake-state S --calibration-state C

**Path safety:** every id taken from the journal (plan, rejection, batch) must be a canonical SHA-256 and every name
one of the allowed sets (the pinned sources, the evaluation artifacts for EVALUATED or VOID_DATA, USDT pair names)
before any path is built. Reads are bounded, regular files, confined to their root (access state, intake state,
app), with no link or Windows reparse point on the path. A missing or malformed external anchor is refused before
anything is read; a mismatched anchor or malformed evidence stops before any source, calibration or intake read.

Exit codes: 0 verified; 2 rejected (mismatch, or recalculation unavailable); 15 refused (state integrity, unsafe
path, malformed evidence, missing anchor, usage).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core import comparison_verifier as CV
from core import paper_contract as PC
from core import paper_verify as PV
from core.research_engine.jobs import GENESIS, canonical, digest_line, iso, parse_iso, sha256_bytes, utcnow

MI, RD = PC.MI, PC.RD
EXIT_OK, EXIT_REJECTED, EXIT_REFUSED = PC.EXIT_OK, PC.EXIT_REJECTED, PC.EXIT_REFUSED
ARMS = PV.ARMS
DAY_MS = PV.DAY_MS
UTC = timezone.utc
# ---- the verifier's own copies of the P4 rules (a change on either side shows up as a mismatch)
PLAN_SCHEMA = "of2.paper_plan_two_phase.v1"
PLAN_NAME, APPROVAL_NAME, ANCHOR_NAME = "PAPER_PLAN.json", "ACCESS_APPROVAL.json", "ANCHOR.txt"
APPROVAL_SCHEMA = "of2.holdout_access_approval.v1"
APPROVAL_STATEMENT = "I approve opening the HOLDOUT once, for this registered plan only, after gates G1-G7 hold."
GATE_DEFAULTS = {"min_screen_pairs": 9, "holdout_cap_bars": 365,
                 "void_data": {"missing_share": 0.5, "wait_days": 7},
                 "dsr": {"bar": 0.95, "population": "every arm registered in this access state (cumulative)"},
                 "independent_positions": {"corr_lookback_bars": 90, "corr_min_rows": 30}}
LOCK_BEFORE = datetime(2027, 1, 1, tzinfo=UTC)
REGISTER_FROM = datetime(2027, 5, 1, tzinfo=UTC)
WARMUP_FIRST, WARMUP_LAST, HOLDOUT_FIRST = date(2027, 1, 1), date(2027, 4, 30), date(2027, 5, 1)
WARMUP_BARS = 120
HOLDOUT_GATE = ("state", "anchor", "lock", "sources", "registration", "approval", "holdout_access",
                "evaluation_record", "labels", "inputs", "power", "warmup", "screen", "void_data")  # all earlier
LABELS = {"FIXTURE_NO_DIFFERENCE": "FIXTURE_NO_DIFFERENCE", "FIXTURE_DIFFERENCE_BROAD_AHEAD": "FIXTURE_BROAD_BETTER",
          "FIXTURE_DIFFERENCE_NARROW_AHEAD": "FIXTURE_NARROW_BETTER"}
FIXTURE_PREFIX = "ZZ"
KIND = {"state": "provenance", "anchor": "provenance", "lock": "provenance", "sources": "provenance",
        "registration": "provenance", "approval": "provenance", "holdout_access": "provenance",
        "evaluation_record": "provenance", "labels": "provenance", "inputs": "recalculation",
        "power": "recalculation", "warmup": "recalculation", "screen": "recalculation", "void_data": "recalculation",
        "holdout_bars": "recalculation", "window": "recalculation", "arm_narrow": "recalculation",
        "arm_broad": "recalculation", "costs": "recalculation", "primary": "recalculation",
        "secondary": "recalculation", "diagnostics": "recalculation"}
NOT_RECALCULATED = ["the plan's choice of rules and the anchor's external publication (provenance only)",
                    "the intake's acceptance of the archives (re-checked by the intake's own ledger, not re-parsed "
                    "from the zip files here)",
                    "the EXPLORATION calibration itself (its record is re-hashed and pinned; the calibration is not "
                    "recomputed)"]
REAL_GAP = {
    "gap": "HOLDOUT bars are served only to the evaluator (core.paper_access.evaluate) under the once-only access "
           "record. Independent recalculation of a REAL evaluation needs a second read of those bars, which the "
           "evaluator-only rule forbids; this verifier therefore gives REAL evaluations provenance checks only.",
    "safe_design_for_review": [
        "read only after the single evaluation is recorded (EVALUATED in the access state and HOLDOUT_OPENED in the "
        "intake for the same plan), so a verifier read can never influence or repeat the test",
        "a dedicated intake path that serves exactly the access record's series, fingerprints and window, read-only, "
        "and appends a VERIFIER_READ journal line naming the verifier's own source hash",
        "the verifier's source hash pinned in the lock and anchor before 2027-01-01, so it cannot be tuned after "
        "the result is known",
        "enabled by its own constant and typed approval, separately from REAL_ACCESS_ENABLED and "
        "REAL_HOLDOUT_SERVING",
        "no writes besides that journal line; outputs labelled verification only"],
    "status": "documented for review; not implemented"}


class Unavailable(Exception):
    """Independent recalculation is not available for this evaluation (REAL or non-fixture data)."""


# ===================================================================================== bounded, confined reads
HEX64, SYMBOL_RE = MI.HEX64_RE, MI.SYMBOL_RE
# The exact pinned source set, held as the SHA-256 of its sorted names (canonical JSON) so this file names no other
# module; a test checks it equals the two-phase module's SOURCES. Each name must also have the plain form below.
PINNED_SOURCES_COUNT = 12
PINNED_SOURCES_SHA256 = "3bb185c516c2c46f4697bde6d2d18e61d2ef8f6bd016185c86e741a199b3b310"
SOURCE_NAME = re.compile(r"^core/(?:[a-z_]+/)?[a-z_]+\.py$")
OWN_SOURCE = "core/paper_access_verify.py"
EVAL_FILES = {"EVALUATED": frozenset({"evaluation.json", "narrow.json", "broad.json"}),
              "VOID_DATA": frozenset({"evaluation.json"})}
EVENT_KINDS = ("LOCKED", "REGISTERED", "APPROVED", "EVALUATED", "REJECTED")
MAX_READ, MAX_SMALL = MI.MAX_MANIFEST_BYTES, MI.MAX_CALIBRATION_BYTES
_COMPONENT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$")      # no separator, drive, stream or space
_DEVICES = {"CON", "PRN", "AUX", "NUL"} | {f"{d}{i}" for d in ("COM", "LPT") for i in range(1, 10)}


def _hex(v) -> bool:
    return isinstance(v, str) and bool(HEX64.fullmatch(v))


def _malformed(detail: str):
    raise PC.Refusal("EVIDENCE_MALFORMED", detail)


def pinned_source_set_ok(names) -> bool:
    """True only for exactly the known pinned source set: plain names whose sorted list has the pinned SHA-256."""
    names = list(names)
    return len(names) == PINNED_SOURCES_COUNT and all(isinstance(n, str) and SOURCE_NAME.fullmatch(n)
                                                      for n in names) \
        and sha256_bytes(canonical(sorted(names)).encode()) == PINNED_SOURCES_SHA256


def _component_ok(c) -> bool:
    return isinstance(c, str) and bool(_COMPONENT.fullmatch(c)) and ".." not in c and not c.endswith(".") \
        and c.split(".")[0].upper() not in _DEVICES


def check_root(path, what: str) -> str:
    """A designated root: an existing real folder, itself not a link or Windows reparse point."""
    if not isinstance(path, str) or not path.strip():
        raise PC.Refusal("UNSAFE_PATH", f"the {what} folder is required")
    root = os.path.abspath(path)
    if MI._is_link(root) or not os.path.isdir(root):
        raise PC.Refusal("UNSAFE_PATH", f"the {what} must be an existing real folder (not a link or reparse point)")
    return root


def scan_tree(root: str, what: str) -> str:
    """Refuse a root holding any link or reparse point, before any code (this verifier's, the intake's or the
    calibration's own readers) reads below it. Links are found before they are entered."""
    for d, dirs, files in os.walk(root, followlinks=False):
        for name in sorted(dirs) + sorted(files):
            if MI._is_link(os.path.join(d, name)):
                rel = os.path.relpath(os.path.join(d, name), root).replace(os.sep, "/")
                raise PC.Refusal("UNSAFE_PATH", f"the {what} holds a link or reparse point ({rel[:120]})")
    return root


def _confined(root: str, parts) -> str:
    """The path ``root/parts...`` after its checks: plain names only, no link or reparse point on any folder below
    the root, inside the root. A missing folder raises OSError."""
    parts = list(parts)
    if not parts or not all(_component_ok(c) for c in parts):
        raise PC.Refusal("UNSAFE_PATH", f"refused path components {[str(c)[:40] for c in parts[:4]]}")
    cur = root
    for c in parts[:-1]:
        cur = os.path.join(cur, c)
        if MI._is_link(cur):
            raise PC.Refusal("UNSAFE_PATH", f"{c}: a folder on the path is a link or reparse point")
        if not os.path.isdir(cur):
            raise FileNotFoundError(cur)
    path = os.path.join(cur, parts[-1])
    if not MI._within(path, root):
        raise PC.Refusal("UNSAFE_PATH", "the path leaves its root")
    return path


def safe_stat(root: str, parts) -> None:
    """A referenced file exists as a regular, non-link file inside the root. Nothing is opened."""
    path = _confined(root, parts)
    if MI._is_link(path):
        raise PC.Refusal("UNSAFE_PATH", f"{parts[-1]}: is a link or reparse point")
    if not stat.S_ISREG(os.lstat(path).st_mode):
        raise PC.Refusal("UNSAFE_PATH", f"{parts[-1]}: is not a regular file")


def safe_read(root: str, parts, limit: int) -> bytes:
    """Read ``root/parts...``: each part a plain name (no separator, drive, stream, '..' or device name), every folder
    below the root and the file itself not a link or reparse point, the file inside the root, regular and at most
    ``limit`` bytes (the intake's existing primitives). A missing file raises OSError."""
    path = _confined(root, parts)
    try:
        return MI._read_regular(path, limit)
    except ValueError as ex:
        raise PC.Refusal("UNSAFE_PATH", f"{parts[-1]}: {ex}")


def due_from(day: date) -> datetime:
    d = day + timedelta(days=1 + GATE_DEFAULTS["void_data"]["wait_days"])
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


def anchor_text(lock: Dict[str, Any], lock_sha: str) -> bytes:
    """The verifier's own rendering of ANCHOR.txt from lock.json."""
    i, pr = lock["intake"], lock["protocol"]
    rows = ["OF2 paper-test preregistration anchor (of2.anchor.v1)", f"mode: {lock['mode']}",
            f"plan_sha256: {lock['plan_sha256']}", f"lock_sha256: {lock_sha}", f"locked_at: {lock['locked_at']}",
            f"calibration_plan_sha256: {lock['calibration']['plan_sha256']}",
            f"calibration_record_sha256: {lock['calibration']['calibration_sha256']}",
            f"intake_policy_sha256: {i['policy_sha256']}", f"intake_journal_sha256: {i['journal_sha256']}",
            f"intake_calibration_sha256: {i['calibration_sha256']}"]
    rows += [f"source {k}: {lock['source_sha256'][k]}" for k in sorted(lock["source_sha256"])]
    rows += [f"holdout: {pr['holdout_first']}..{pr['holdout_last']}", f"evaluation_due: {pr['evaluation_due']}",
             f"label: {lock['label']}"]
    return ("\n".join(rows) + "\n").encode("utf-8")


def source_sha256(rel: str, allowed=frozenset()) -> str:
    """The hash of one known source file: this verifier, or a name in ``allowed`` (a lock's source set that has
    already passed ``pinned_source_set_ok``). Any other name is refused unread."""
    if not (isinstance(rel, str) and SOURCE_NAME.fullmatch(rel)) or (rel != OWN_SOURCE and rel not in allowed):
        _malformed(f"{str(rel)[:80]!r} is not one of the known pinned sources")
    data = safe_read(PC.APP_ROOT, rel.split("/"), MAX_READ)
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def missing_days(series: Dict[str, Optional[Tuple[date, date]]], first: date, last: date) -> Dict[str, Optional[date]]:
    """Per pair, the first day in first..last without a bar (series never bridge a gap)."""
    out = {}
    for s, span in sorted(series.items()):
        if span is None or span[0] > first:
            out[s] = first
        elif span[1] < last:
            out[s] = span[1] + timedelta(days=1)
        else:
            out[s] = None
    return out


def void_days(missing: Dict[str, Optional[date]], now: datetime) -> Tuple[List[str], List[Dict[str, Any]]]:
    pending = sorted(s for s, d in missing.items() if d is not None and now < due_from(d))
    days: Dict[date, List[str]] = {}
    for s, d in missing.items():
        if d is not None:
            days.setdefault(d, []).append(s)
    active, out = len(missing), []
    for d in sorted(days):
        k = len(days[d])
        if now >= due_from(d) and active and k / active >= GATE_DEFAULTS["void_data"]["missing_share"]:
            out.append({"date": d.isoformat(), "missing": k, "active": active, "symbols": sorted(days[d])})
        active -= k
    return pending, out


# ===================================================================================== the access state, replayed here
def _chain(raw: bytes) -> List[Dict[str, Any]]:
    """The journal's hash chain (RL0's scheme), checked line by line."""
    try:
        lines = raw.decode("utf-8").split("\n")
    except UnicodeDecodeError:
        raise PC.Refusal("STATE_INTEGRITY", "the journal is not UTF-8")
    if lines and lines[-1] == "":
        lines.pop()
    out, prev = [], GENESIS
    for i, line in enumerate(lines, 1):
        try:
            e = json.loads(line)
        except ValueError:
            raise PC.Refusal("STATE_INTEGRITY", f"journal line {i} is not JSON")
        if not isinstance(e, dict) or e.get("prev_sha256") != prev:
            raise PC.Refusal("STATE_INTEGRITY", f"journal line {i}: chain broken")
        prev = digest_line(line)
        out.append(e)
    return out


def _event_files(n: int, e: Dict[str, Any]) -> Tuple[List[str], Dict[str, str]]:
    """(folder parts, {file name: sha256}) of one event, validated before any path is built: canonical SHA-256 ids,
    a known event kind, and exactly the allowed evaluation artifacts for its status."""
    kind = e.get("event")
    if kind not in EVENT_KINDS or parse_iso(e.get("time")) is None:
        _malformed(f"journal line {n}: unknown event or time")
    if kind == "REJECTED":
        r = e.get("rejection_sha256")
        if not _hex(r):
            _malformed(f"journal line {n}: the rejection id is not a SHA-256")
        return ["rejections"], {r + ".json": r}
    psha = e.get("plan_sha256")
    if not _hex(psha):
        _malformed(f"journal line {n}: the plan id is not a SHA-256")
    if kind == "LOCKED":
        sub, want = "locks", {PLAN_NAME: psha, "lock.json": e.get("lock_sha256"), ANCHOR_NAME: e.get("anchor_sha256")}
    elif kind == "REGISTERED":
        sub, want = "registrations", {"registration.json": e.get("registration_sha256")}
    elif kind == "APPROVED":
        sub, want = "approvals", {APPROVAL_NAME: e.get("approval_sha256")}
    else:
        files, status = e.get("files"), e.get("status")
        if status not in EVAL_FILES or not isinstance(files, dict) or set(files) != EVAL_FILES[status]:
            _malformed(f"journal line {n}: an evaluation must list exactly the allowed artifacts for its status "
                       f"({str(status)[:20]!r})")
        sub, want = "evaluations", dict(files)
    if not all(_hex(v) for v in want.values()):
        _malformed(f"journal line {n}: an artifact hash is not a SHA-256")
    return [sub, psha], want


def replay(state_dir: str) -> Dict[str, Any]:
    """Every event of the access state with its files re-hashed. All ids and names are validated for the whole
    journal before the first artifact is read; every read is bounded and confined to the state folder.
    Duplicates are kept (and later rejected). Each event keeps its place in the journal (``seq``, the line number
    in the hash chain): the order of a plan's events is judged by that sequence, never by their timestamps alone."""
    root = scan_tree(check_root(MI._check_state_dir(state_dir), "access state"), "access state")
    try:
        entries = _chain(safe_read(root, ["journal.jsonl"], MAX_READ))
    except OSError as ex:
        raise PC.Refusal("STATE_INTEGRITY", f"the journal is unreadable ({ex.__class__.__name__})")
    planned = [(n, e, *_event_files(n, e)) for n, e in enumerate(entries, 1)]
    events: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for n, e, folder, want in planned:
        files = {}
        try:
            for name, sha in sorted(want.items()):
                raw = safe_read(root, folder + [name], MAX_SMALL if folder[0] == "rejections" else MAX_READ)
                if sha256_bytes(raw) != sha:
                    raise ValueError(f"{folder[0]}/{name}")
                files[name] = raw
        except (OSError, ValueError) as ex:
            raise PC.Refusal("STATE_INTEGRITY", f"journal line {n} ({e['event']}) failed its check ({ex})")
        if e["event"] != "REJECTED":
            events.setdefault(e["plan_sha256"], {}).setdefault(e["event"], []).append(
                {"event": e, "files": files, "time": parse_iso(e["time"]), "seq": n})   # seq: its journal line
    return events


def check_evidence(plan, lock, reg, e) -> None:
    """The structure later reads depend on, validated before any source, calibration or intake read."""
    try:
        src = lock["source_sha256"]
        if not isinstance(src, dict) or not pinned_source_set_ok(src) or not all(_hex(v) for v in src.values()):
            _malformed("the lock must pin exactly the known source set, each by SHA-256")
        pins = [plan["calibration"]["plan_sha256"], plan["calibration"]["calibration_sha256"],
                lock["calibration"]["plan_sha256"], lock["calibration"]["calibration_sha256"],
                lock["intake"]["calibration_sha256"]]
        if not all(_hex(v) for v in pins):
            _malformed("the calibration pins must be SHA-256 values")
        cands = plan["candidates"]["symbols"]
        if not isinstance(cands, dict) or not cands or not all(
                isinstance(k, str) and SYMBOL_RE.fullmatch(k) and _hex(v) for k, v in cands.items()) or \
                set(plan["candidates"]["clusters"]) != set(cands):
            _malformed("the candidates must be USDT pair names with SHA-256 fingerprints")
        for arm in ARMS:
            if not set(reg["arms"][arm]["symbols"]) <= set(cands):
                _malformed(f"the {arm} arm names pairs outside the candidates")
        wf = reg["warmup"]["fingerprints"]
        if set(wf) != set(cands) or not all(v is None or _hex(v) for v in wf.values()):
            _malformed("the WARMUP fingerprints must cover exactly the candidates")
        hf = (e.get("holdout") or {}).get("fingerprints") or {}
        if not all(isinstance(k, str) and SYMBOL_RE.fullmatch(k) and _hex(v) for k, v in hf.items()):
            _malformed("the holdout fingerprints must be USDT pair names with SHA-256 values")
    except (KeyError, TypeError, AttributeError) as ex:
        _malformed(f"the lock, plan, registration or evaluation is incomplete ({ex.__class__.__name__}: {ex})")


# ===================================================================================== intake and calibration, replayed
INTAKE_IDS = {"BATCH_ACCEPTED": ("batch_sha256", "result_sha256"), "CALIBRATION_PINNED": ("calibration_sha256",),
              "HOLDOUT_OPENED": ("access_sha256", "plan_sha256"), "BATCH_REJECTED": ("rejection_sha256",),
              "CALIBRATION_REJECTED": ("rejection_sha256",)}
CAL_IDS = {"PREREGISTERED": ("plan_sha256", "registration_sha256"),
           "RUN_COMPLETED": ("plan_sha256", "report_sha256", "calibration_sha256"), "REJECTED": ("rejection_sha256",)}
ROLES = (MI.EXPLORATION, MI.WARMUP, MI.HOLDOUT)
CAL_RECORD = "calibration/COST_CALIBRATION.json"
CAL_OUTPUTS = (CAL_RECORD, "calibration/calibration_table.csv", "calibration/CALIBRATION_PLAN.json")
COST_MODEL = "per_pair_calibrated: fee + half_spread[pair] + Y * sigma_daily[pair] * sqrt(trade / ADV_t)"


def _day(v) -> Optional[date]:
    try:
        return date.fromisoformat(v) if isinstance(v, str) else None
    except ValueError:
        return None


def _rel(path, max_parts: int = 5) -> Optional[List[str]]:
    """A safe relative path ('a/b.txt'): 1..max_parts plain names, else None."""
    if not isinstance(path, str):
        return None
    parts = path.split("/")
    return parts if 1 <= len(parts) <= max_parts and all(_component_ok(c) for c in parts) else None


def _journal(root: str, ids: Dict[str, Tuple[str, ...]], what: str) -> List[Dict[str, Any]]:
    """A state journal's chain, with every event's kind, time and ids validated before any artifact path is built."""
    try:
        entries = _chain(safe_read(root, ["journal.jsonl"], MAX_READ))
    except OSError as ex:
        raise PC.Refusal("STATE_INTEGRITY", f"the {what} journal is unreadable ({ex.__class__.__name__})")
    for n, e in enumerate(entries, 1):
        kind = e.get("event")
        if kind not in ids or parse_iso(e.get("time")) is None or not all(_hex(e.get(k)) for k in ids[kind]):
            _malformed(f"{what} journal line {n}: unknown event, time or a non-SHA-256 id")
    return entries


def _batch_result(b: str, res: Any, pol: str) -> Dict[str, Any]:
    """One intake batch result, nested records included, validated before anything it names is touched."""
    if not isinstance(res, dict) or res.get("batch_sha256") != b or res.get("role") not in ROLES or \
            res.get("policy_sha256") != pol or not isinstance(res.get("segments"), dict) or \
            not isinstance(res.get("files"), list):
        _malformed(f"intake batch {b[:12]}: the result record is malformed")
    for sym, seg in res["segments"].items():
        first, last = (_day(seg.get(k)) if isinstance(seg, dict) else None for k in ("first_date", "last_date"))
        if not (isinstance(sym, str) and SYMBOL_RE.fullmatch(sym)) or first is None or last is None or \
                not _hex(seg.get("csv_sha256")) or not PC._int(seg.get("rows")) or \
                (last - first).days + 1 != seg["rows"]:
            _malformed(f"intake batch {b[:12]}: a segment record is malformed")
    for fr in res["files"]:
        if not isinstance(fr, dict) or fr.get("symbol") not in res["segments"] or _day(fr.get("date")) is None or \
                not (_hex(fr.get("archive_sha256")) and _hex(fr.get("checksum_sha256"))):
            _malformed(f"intake batch {b[:12]}: a file record is malformed")
    return res


def _access_record(rec: Any) -> Dict[str, Any]:
    w = rec.get("window") if isinstance(rec, dict) else None
    if not isinstance(rec, dict) or not isinstance(rec.get("symbols"), dict) or not all(
            isinstance(k, str) and SYMBOL_RE.fullmatch(k) and _hex(v) for k, v in rec["symbols"].items()) or \
            not isinstance(w, dict) or _day(w.get("first")) is None or _day(w.get("last")) is None or \
            not isinstance(rec.get("mode"), str):
        _malformed("the intake's holdout access record is malformed")
    return rec


def intake_ledger(intake_state: str) -> Dict[str, Any]:
    """The intake's accepted state, replayed here with confined, bounded reads and validated ids and records. Series
    coverage and fingerprints come from the batch records only: no segment CSV is opened (HOLDOUT bars stay
    unread); a segment is opened later only where it is used, and re-hashed there."""
    root = scan_tree(check_root(intake_state, "intake state"), "intake state")
    pol = MI.policy_sha256()
    entries = _journal(root, INTAKE_IDS, "intake")
    for n, e in enumerate(entries, 1):
        if e.get("policy_sha256") != pol or (e["event"] == "CALIBRATION_PINNED" and not (
                isinstance(e.get("evidence"), list) and all(_hex(x) for x in e["evidence"]))):
            _malformed(f"intake journal line {n}: another policy or a non-SHA-256 evidence id")
    series: Dict[Tuple[str, str], Dict[str, Any]] = {}
    out: Dict[str, Any] = {"root": root, "series": series, "calibration": None, "holdout_access": None}
    try:
        if entries:
            pinned = json.loads(safe_read(root, ["POLICY.json"], MAX_SMALL).decode("utf-8"))
            if pinned.get("policy_sha256") != pol or sha256_bytes(canonical(pinned.get("policy")).encode()) != pol:
                raise PC.Refusal("POLICY_CHANGED", "the intake's pinned policy differs from this code's policy")
        for n, e in enumerate(entries, 1):
            kind = e["event"]
            if kind == "BATCH_ACCEPTED":
                b = e["batch_sha256"]
                raw = safe_read(root, ["batches", b, "result.json"], MAX_READ)
                if sha256_bytes(raw) != e["result_sha256"]:
                    raise ValueError("result.json")
                res = _batch_result(b, json.loads(raw.decode("utf-8")), pol)
                if sha256_bytes(safe_read(root, ["raw", b], MAX_READ)) != b:
                    raise ValueError("manifest copy")
                for fr in res["files"]:
                    safe_stat(root, ["raw", fr["archive_sha256"]])
                    safe_stat(root, ["raw", fr["checksum_sha256"]])
                for sym, seg in sorted(res["segments"].items()):
                    ser = series.setdefault((res["role"], sym), {"segments": [], "first": seg["first_date"], "bars": 0})
                    ser["segments"].append((b, seg["csv_sha256"], seg["rows"]))
                    ser["last"], ser["bars"] = seg["last_date"], ser["bars"] + seg["rows"]
            elif kind == "CALIBRATION_PINNED":
                c = e["calibration_sha256"]
                if out["calibration"] is not None or \
                        sha256_bytes(safe_read(root, ["calibration", c + ".json"], MAX_SMALL)) != c:
                    raise ValueError("calibration pin")
                for x in e["evidence"]:
                    safe_stat(root, ["raw", x])
                out["calibration"] = {"sha256": c}
            elif kind == "HOLDOUT_OPENED":
                a = e["access_sha256"]
                raw = safe_read(root, ["access", a + ".json"], MAX_SMALL)
                if out["holdout_access"] is not None or sha256_bytes(raw) != a:
                    raise ValueError("holdout access record")
                rec = _access_record(json.loads(raw.decode("utf-8")))
                if rec.get("plan_sha256") != e["plan_sha256"]:
                    raise ValueError("holdout access plan")
                out["holdout_access"] = {"sha256": a, "opened_at": e["time"], "record": rec}
            else:
                r = e["rejection_sha256"]
                if sha256_bytes(safe_read(root, ["rejections", r + ".json"], MAX_READ)) != r:
                    raise ValueError("rejection record")
    except (OSError, ValueError, AttributeError, TypeError) as ex:
        raise PC.Refusal("STATE_INTEGRITY", f"the intake state failed the verifier's replay ({ex})")
    for ser in series.values():
        ser["fingerprint"] = sha256_bytes(canonical({"policy_sha256": pol,
                                                     "segments": [x[1] for x in ser["segments"]]}).encode())
    return out


def calibration_ledger(calibration_state: str) -> Dict[str, Any]:
    """The calibration state replayed here: every plan, run and rejection id, the fee-evidence path and the run
    output names validated before use; reads confined to the calibration folder and bounded."""
    root = scan_tree(check_root(calibration_state, "calibration state"), "calibration state")
    entries = _journal(root, CAL_IDS, "calibration")
    plans: Dict[str, str] = {}
    runs: Dict[str, Dict[str, Any]] = {}
    try:
        for n, e in enumerate(entries, 1):
            kind = e["event"]
            if kind == "PREREGISTERED":
                p = e["plan_sha256"]
                raw = safe_read(root, ["plans", p, "registration.json"], MAX_SMALL)
                if sha256_bytes(raw) != e["registration_sha256"]:
                    raise ValueError("registration")
                reg = json.loads(raw.decode("utf-8"))
                fe = reg.get("fee_evidence") if isinstance(reg, dict) else None
                parts = _rel(fe.get("path")) if isinstance(fe, dict) else None
                if parts is None or not _hex(fe.get("sha256")) or reg.get("plan_sha256") != p:
                    _malformed(f"calibration journal line {n}: the registration's fee evidence path or ids are "
                               "malformed")
                if sha256_bytes(safe_read(root, ["plans", p, "plan", "CALIBRATION_PLAN.json"], MAX_SMALL)) != p or \
                        sha256_bytes(safe_read(root, ["plans", p, "plan"] + parts, MI.MAX_EVIDENCE_BYTES)) != \
                        fe["sha256"]:
                    raise ValueError("plan or fee evidence")
                plans[p] = fe["path"]
            elif kind == "RUN_COMPLETED":
                p = e["plan_sha256"]
                if p not in plans:
                    raise ValueError("a run without its preregistration")
                raw = safe_read(root, ["runs", p, "report.json"], MAX_SMALL)
                if sha256_bytes(raw) != e["report_sha256"]:
                    raise ValueError("report")
                rep = json.loads(raw.decode("utf-8"))
                outs = rep.get("outputs") if isinstance(rep, dict) else None
                allowed = set(CAL_OUTPUTS) | {"calibration/" + plans[p]}
                if not isinstance(outs, dict) or set(outs) - allowed or CAL_RECORD not in outs or \
                        not all(_hex(v) for v in outs.values()):
                    _malformed(f"calibration journal line {n}: the run's output names are not the allowed set")
                files = {}
                for rel, sha in sorted(outs.items()):
                    files[rel] = safe_read(root, ["runs", p] + rel.split("/"), MI.MAX_EVIDENCE_BYTES)
                    if sha256_bytes(files[rel]) != sha:
                        raise ValueError(rel)
                if rep.get("plan_sha256") != p or rep.get("calibration_sha256") != e["calibration_sha256"] or \
                        sha256_bytes(files[CAL_RECORD]) != e["calibration_sha256"]:
                    raise ValueError("run record")
                runs[p] = {"mode": rep.get("mode"), "calibration_sha256": e["calibration_sha256"],
                           "record": files[CAL_RECORD]}
            else:
                r = e["rejection_sha256"]
                if sha256_bytes(safe_read(root, ["rejections", r + ".json"], MAX_SMALL)) != r:
                    raise ValueError("rejection record")
    except (OSError, ValueError, AttributeError, TypeError) as ex:
        raise PC.Refusal("STATE_INTEGRITY", f"the calibration state failed the verifier's replay ({ex})")
    return {"runs": runs}


def derive_costs(plan: Dict[str, Any], cled: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    """The per-pair costs from the pinned calibration record's bytes (as validated by ``calibration_ledger``)."""
    pin = plan["calibration"]
    run = cled["runs"].get(pin["plan_sha256"])
    if run is None:
        return ["INPUT_MISSING: the pinned calibration run does not exist in the calibration state"], {}
    if run["calibration_sha256"] != pin["calibration_sha256"]:
        return ["INPUT_MISMATCH: the calibration record hash differs from the plan's pin"], {}
    P = []
    if plan["mode"] == PC.FIXTURE and run["mode"] != PC.FIXTURE:
        P.append("PLAN_SCHEMA: a FIXTURE plan must use a FIXTURE calibration")
    try:
        comp = json.loads(run["record"].decode("utf-8"))["components"]
        hs, sl = comp["spread"]["parameters"], comp["slippage"]["parameters"]
        syms = sorted(plan["candidates"]["symbols"])
        missing = [x for x in syms if x not in hs or f"{x}.sigma_daily" not in sl]
        if missing:
            P.append(f"INPUT_MISSING: the calibration has no per-pair costs for {', '.join(missing)}")
        if date.fromisoformat(comp["spread"]["data_window"][1]) >= date.fromisoformat(plan["protocol"]["warmup_first"]):
            P.append("HOLDOUT_LEAKAGE: the calibration data reaches the warm-up")
        costs = {"model": COST_MODEL, "fee_per_side": comp["fee"]["parameters"]["taker_per_side"],
                 "impact_y": sl["Y"], "half_spread": {x: hs[x] for x in syms if x in hs},
                 "sigma_daily": {x: sl[f"{x}.sigma_daily"] for x in syms if f"{x}.sigma_daily" in sl},
                 "status": {k: v["status"] for k, v in comp.items()},
                 "calibration_sha256": pin["calibration_sha256"], **plan["costs"]}
    except (ValueError, KeyError, TypeError, AttributeError, IndexError) as ex:
        return P + [f"INPUT_MISMATCH: the pinned calibration record is incomplete ({ex.__class__.__name__})"], {}
    return P, costs


# ===================================================================================== bars straight from the segments
def series_spans(iled: Dict[str, Any], role: str, symbols) -> Dict[str, Optional[Tuple[date, date]]]:
    out = {}
    for s in symbols:
        ser = iled["series"].get((role, s))
        out[s] = None if ser is None else (date.fromisoformat(ser["first"]), date.fromisoformat(ser["last"]))
    return out


def read_segments(intake_state: str, role: str, symbols, window: Tuple[date, date],
                  holdout_record: Optional[Dict[str, Any]] = None,
                  ledger: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, list], Dict[str, Optional[str]]]:
    """The bars of ``symbols`` in ``role``, opened from the intake's segment CSVs only here, each re-hashed and
    row-counted against the verifier's replayed ledger at the point of read; fingerprints re-derived from what was
    read. HOLDOUT is refused before anything is read unless the record is an opened FIXTURE record listing these
    fixture symbols (the caller has already checked the lock, registration, approval and access)."""
    symbols = list(symbols)
    if not all(isinstance(x, str) and SYMBOL_RE.fullmatch(x) for x in symbols):
        _malformed("segment reads take USDT pair names only")
    if role == MI.HOLDOUT:
        if holdout_record is None or holdout_record.get("mode") != PC.FIXTURE or not set(symbols) <= set(
                holdout_record.get("symbols", {})) or not all(x.startswith(FIXTURE_PREFIX) for x in symbols):
            raise Unavailable("INDEPENDENT_REAL_RECALCULATION_UNAVAILABLE: holdout bars are read only for an opened "
                              "FIXTURE access record of fixture symbols")
    led = ledger if ledger is not None else intake_ledger(intake_state)
    root = led["root"]
    segs: Dict[str, List[str]] = {x: [] for x in symbols}
    rows: Dict[str, list] = {x: [] for x in symbols}
    for x in symbols:
        for b, csha, n in (led["series"].get((role, x)) or {"segments": []})["segments"]:
            data = safe_read(root, ["batches", b, x + ".csv"], MAX_READ)
            got = RD.csv_to_rows(data)
            if sha256_bytes(data) != csha or len(got) != n:
                raise CV.ValidationFailure(f"{x}: segment of batch {b[:12]} differs from its record")
            segs[x].append(csha)
            rows[x] += got
    fps = {x: (sha256_bytes(canonical({"policy_sha256": MI.policy_sha256(), "segments": v}).encode()) if v else None)
           for x, v in segs.items()}
    lo, hi = PC.day_ms(window[0]), PC.day_ms(window[1])
    return {x: sorted((r for r in v if lo <= r["created_at"] <= hi), key=lambda r: r["created_at"])
            for x, v in rows.items()}, fps


# ===================================================================================== the held-pairs path (diagnostic)
def held_path(p, cols, tg, start, end, risk, c) -> Tuple[np.ndarray, List[np.ndarray]]:
    """PV's 1x per-pair cost path again, keeping the held columns of each bar (for the independent positions)."""
    h, equity, nets, held = np.zeros(cols.size), float(risk["starting_capital"]), [], []
    for i, t in enumerate(range(start, end)):
        w, adv, gone = tg[i]["w"].copy(), tg[i]["adv"], tg[i]["gone"]
        w[gone] = 0.0
        cap = np.where(adv > 0, risk["max_participation"] * adv / equity, 0.0)
        w = np.where((w - h > cap) & ~gone, h + cap, w)
        trade = np.abs(w - h)
        cost = CV.fsum(trade * PV._cost(trade, equity, adv, cols, c) * np.where(gone, c["delist"], 1.0))
        r = np.where(w > 0, np.nan_to_num(p["ret"][t, cols]), 0.0)
        gross = CV.fsum(w * r)
        drift = w * (1.0 + r)
        if t == end - 1:
            hx = drift / max(1.0 + gross - cost, 1e-12)
            cost += CV.fsum(hx * PV._cost(hx, equity, adv, cols, c))
        net = gross - cost
        held.append(cols[w > 0])
        nets.append(net)
        equity *= 1.0 + net
        h = drift / max(1.0 + net, 1e-12)
    return np.array(nets), held


def _effective(p, held, start) -> Dict[str, Any]:
    ex = GATE_DEFAULTS["independent_positions"]
    vals = [CV._eff_positions(p, cols, start + i, ex) for i, cols in enumerate(held)]
    ok = [v for v in vals if v is not None]
    return {"bars": len(held), "bars_unavailable": len(vals) - len(ok),
            "mean": float(np.mean(ok)) if ok else None, "min": float(np.min(ok)) if ok else None,
            "max": float(np.max(ok)) if ok else None,
            "mean_positions_held": float(np.mean([c.size for c in held])) if held else None}


# ===================================================================================== the checks
LIFECYCLE = ("LOCKED", "REGISTERED", "APPROVED", "EVALUATED")


def lifecycle_order(ev: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    """Problems with the journal order of one plan's events. Every LOCKED line must come before every REGISTERED
    line, which must come before every APPROVED line, which must come before every EVALUATED line. Judged by the
    journal sequence alone, so equal timestamps cannot hide an event recorded out of order."""
    seqs = [(kind, sorted(x["seq"] for x in ev.get(kind, []))) for kind in LIFECYCLE]
    seqs = [(kind, s) for kind, s in seqs if s]
    if all(a[1][-1] < b[1][0] for a, b in zip(seqs, seqs[1:])):
        return []
    where = ", ".join(f"{kind} at line {'/'.join(str(n) for n in s)}" for kind, s in seqs)
    return [f"the journal records this plan's events out of order ({where}): LOCKED, REGISTERED, APPROVED and "
            f"EVALUATED must follow one another in the journal, whatever their timestamps"]


def _one(ev: Dict[str, List[Dict[str, Any]]], kind: str, problems: List[str]) -> Optional[Dict[str, Any]]:
    got = ev.get(kind, [])
    if len(got) != 1:
        problems.append(f"{len(got)} {kind} events for this plan (exactly one is required: no replay)")
        return got[0] if got else None
    return got[0]


def _verify(state_dir, plan_sha, anchor, intake_state, calibration_state) -> Tuple[Dict[str, List[str]], Dict]:
    C: Dict[str, List[str]] = {k: [] for k in KIND}
    info: Dict[str, Any] = {"recalculated": False, "stopped_before_dependent_reads": True}
    if not _hex(plan_sha):
        _malformed("the plan id must be a SHA-256")
    if not _hex(anchor):
        raise PC.Refusal("ANCHOR_REQUIRED", "an externally supplied anchor SHA-256 is required; nothing is read "
                         "without it")
    events = replay(state_dir)
    ev = events.get(plan_sha, {})
    if len(events) != 1:
        C["state"].append(f"the access state holds {len(events)} plans; exactly one is allowed")
    lk_e, rg_e = _one(ev, "LOCKED", C["state"]), _one(ev, "REGISTERED", C["state"])
    ap_e, ev_e = _one(ev, "APPROVED", C["approval"]), _one(ev, "EVALUATED", C["evaluation_record"])
    C["state"] += lifecycle_order(ev)               # a state problem stops before any WARMUP or HOLDOUT segment read
    if lk_e is None or rg_e is None or ev_e is None:
        C["state"].append("the plan is not locked, registered and evaluated in this state")
        return C, info
    lock_raw, plan_raw, anchor_raw = (lk_e["files"][k] for k in ("lock.json", PLAN_NAME, ANCHOR_NAME))
    lock, plan = json.loads(lock_raw.decode("utf-8")), json.loads(plan_raw.decode("utf-8"))
    reg = json.loads(rg_e["files"]["registration.json"].decode("utf-8"))
    evf = {k: json.loads(v.decode("utf-8")) for k, v in ev_e["files"].items()}
    e = evf.get("evaluation.json", {})
    rsha, asha = rg_e["event"]["registration_sha256"], (ap_e["event"]["approval_sha256"] if ap_e else None)
    check_evidence(plan, lock, reg, e)

    # ---- provenance: the externally supplied anchor, first; nothing dependent is read unless it holds
    a = C["anchor"]
    if not anchor == sha256_bytes(anchor_raw) == lk_e["event"]["anchor_sha256"]:
        a.append("ANCHOR.txt does not hash to the externally supplied anchor")
    if anchor_text(lock, lk_e["event"]["lock_sha256"]) != anchor_raw:
        a.append("ANCHOR.txt does not re-derive from lock.json")
    if a:
        return C, info
    info["stopped_before_dependent_reads"] = False
    lo = C["lock"]
    if sha256_bytes(plan_raw) != plan_sha or lock.get("plan_sha256") != plan_sha or plan.get("schema") != PLAN_SCHEMA:
        lo.append("the stored plan does not hash to the plan id or is not a two-phase plan")
    if plan.get("gates") != GATE_DEFAULTS or lock.get("gates") != GATE_DEFAULTS:
        lo.append("the gates differ from the pack defaults")
    pr = plan.get("protocol", {})
    if (pr.get("warmup_first"), pr.get("warmup_bars"), pr.get("holdout_first")) != ("2027-01-01", 120, "2027-05-01"):
        lo.append("the protocol differs from the approved dates")
    if not lk_e["time"] < LOCK_BEFORE or iso(lk_e["time"]) != lock.get("locked_at"):
        lo.append("the lock was not recorded before 2027-01-01 at its stated time")
    if lock.get("real_access_enabled") is not False:
        lo.append("the lock does not record real access as disabled")
    srcs = lock["source_sha256"]                    # exactly the pinned set (check_evidence)
    known = frozenset(srcs)
    C["sources"] = [f"{k}: changed since the lock (stale method)" for k in sorted(srcs)
                    if source_sha256(k, known) != srcs[k]]
    lab = C["labels"]
    for name, rec in (("lock", lock), ("registration", reg), ("evaluation", e)):
        lab += [f"{name}: {k} is not false" for k in PC.FLAGS_FALSE if rec.get(k) is not False]
    if plan.get("mode") != PC.FIXTURE or e.get("mode") != PC.FIXTURE or reg.get("mode") != PC.FIXTURE:
        lab.append("only FIXTURE two-phase evaluations exist while real access is disabled")
    if PC.REAL_CONFIRMATORY_ACCESS or MI.REAL_HOLDOUT_SERVING:
        lab.append("a production real-access flag is on")
    if e.get("evidence") != lock.get("label") or reg.get("label") != lock.get("label"):
        lab.append("the fixture label is missing or changed")

    # ---- provenance: registration, approval, evaluation record
    r = C["registration"]
    if reg.get("plan_sha256") != plan_sha or reg.get("lock_sha256") != lk_e["event"]["lock_sha256"] or \
            reg.get("anchor_sha256") != lk_e["event"]["anchor_sha256"]:
        r.append("the registration does not name this plan's lock and anchor")
    if not REGISTER_FROM <= rg_e["time"] or iso(rg_e["time"]) != reg.get("registered_at"):
        r.append("registered before 2027-05-01 or at another time than recorded")
    ap = C["approval"]
    if ap_e is None:
        ap.append("no typed approval (G7): an unapproved evaluation")
    else:
        rec = json.loads(ap_e["files"][APPROVAL_NAME].decode("utf-8"))
        at = parse_iso(rec.get("approved_at"))
        if rec.get("schema") != APPROVAL_SCHEMA or rec.get("statement") != APPROVAL_STATEMENT:
            ap.append("the approval schema or statement differs")
        if (rec.get("plan_sha256"), rec.get("registration_sha256"), rec.get("anchor_sha256")) != (
                plan_sha, rsha, lk_e["event"]["anchor_sha256"]):
            ap.append("the approval names another plan, registration or anchor")
        if at is None or not rg_e["time"] <= at <= ap_e["time"] <= ev_e["time"]:
            ap.append("the approval is not between the registration and the evaluation")
    er = C["evaluation_record"]
    last = PC.holdout_last(plan) if "holdout_bars" in pr else None
    if (e.get("plan_sha256"), e.get("registration_sha256"), e.get("anchor_sha256"), e.get("approval_sha256")) != (
            plan_sha, rsha, lk_e["event"]["anchor_sha256"], asha):
        er.append("the evaluation does not name this plan's registration, anchor and approval")
    if last is None or ev_e["time"] < due_from(last):
        er.append("evaluated before the last holdout day was due")
    if ev_e["event"].get("status") != e.get("status") or e.get("status") not in ("EVALUATED", "VOID_DATA"):
        er.append("the evaluation status is inconsistent")
    if ev_e["time"] >= parse_iso(plan.get("expires_at")):
        er.append("evaluated after the plan expired")
    if e.get("status") == "EVALUATED" and e.get("gates") != {g: "passed" for g in ("G1", "G2", "G3", "G4", "G5", "G6",
                                                                                 "G7")}:
        er.append("the evaluation does not record every gate as passed")

    # ---- provenance: the once-only opening in the intake
    iled = intake_ledger(intake_state)
    ha = iled["holdout_access"]
    h = C["holdout_access"]
    hold_rec = None
    if e.get("status") == "VOID_DATA":
        if ha is not None and ha["record"]["plan_sha256"] == plan_sha:
            h.append("a VOID_DATA evaluation must leave the holdout unopened")
    elif ha is None:
        h.append("the intake records no holdout opening for this evaluation")
    else:
        hold_rec = ha["record"]
        want = {"plan_sha256": plan_sha, "registration_sha256": rsha, "approval_sha256": asha,
                "anchor_sha256": lk_e["event"]["anchor_sha256"], "mode": plan.get("mode"),
                "window": {"first": HOLDOUT_FIRST.isoformat(), "last": last.isoformat() if last else None}}
        if {k: hold_rec.get(k) for k in want} != want:
            h.append("the intake's access record belongs to another plan, registration, approval or window")
        if ha["sha256"] != e.get("holdout", {}).get("access_sha256") or \
                hold_rec.get("symbols") != e.get("holdout", {}).get("fingerprints"):
            h.append("the evaluation cites another access record or other holdout fingerprints")
        opened = parse_iso(ha["opened_at"])
        if ap_e is None or not (ap_e["time"] <= opened <= ev_e["time"]) or last is None or opened < due_from(last):
            h.append("the holdout was opened before the approval or the due date, or after the evaluation")
        if set(hold_rec.get("symbols", {})) - set(reg.get("arms", {}).get("broad", {}).get("symbols", [])):
            h.append("the holdout was opened for pairs outside the registered arms")
        for x, fp in sorted(hold_rec.get("symbols", {}).items()):   # pins compared on the replayed metadata, so a
            got = iled["series"].get((MI.HOLDOUT, x))               # missing or later batch opens no HOLDOUT file
            if got is None or got["fingerprint"] != fp:
                h.append(f"{x}: the intake's HOLDOUT series is missing or differs from the access record's pin")

    # ---- pinned inputs now (the verifier's own replays) and the per-pair costs; recalculation of power
    for x, fp in sorted(plan["candidates"]["symbols"].items()):
        got = iled["series"].get((MI.EXPLORATION, x))
        if got is None or got["fingerprint"] != fp:
            C["inputs"].append(f"INPUT_MISMATCH: {x}: the EXPLORATION series differs from the plan's pin")
    ip, costs = derive_costs(plan, calibration_ledger(calibration_state))
    C["inputs"] += ip + ([] if ip or costs == lock.get("costs") else ["the per-pair costs differ from the lock"])
    cal = iled["calibration"]
    if (cal["sha256"] if cal else None) != lock.get("intake", {}).get("calibration_sha256"):
        C["inputs"].append("the intake's pinned calibration differs from the lock")
    try:
        mh = CV.min_holdout(plan["power"])["min_holdout_bars"]
        if mh != lock["power"]["min_holdout_bars"] or not mh <= pr["holdout_bars"] <= GATE_DEFAULTS["holdout_cap_bars"]:
            C["power"].append(f"recomputed minimum holdout {mh} vs locked {lock['power']['min_holdout_bars']}")
    except (CV.ValidationFailure, KeyError, TypeError) as ex:
        C["power"].append(str(ex))
    if any(C[k] for k in ("state", "lock", "inputs")):
        return C, info

    # ---- recalculation: warm-up, screen, VOID_DATA
    cands = sorted(plan["candidates"]["symbols"])
    wrows, wfps = read_segments(intake_state, MI.WARMUP, cands, (WARMUP_FIRST, WARMUP_LAST), ledger=iled)
    if wfps != reg["warmup"]["fingerprints"]:
        C["warmup"].append("the WARMUP fingerprints re-derived from the segments differ from the registration")
    wmiss = missing_days(series_spans(iled, MI.WARMUP, cands), WARMUP_FIRST, WARMUP_LAST)
    wpend, wvoid = void_days(wmiss, rg_e["time"])
    if wpend or wvoid or {s: (d.isoformat() if d else None) for s, d in wmiss.items()} != reg["warmup"]["missing_days"]:
        C["warmup"].append("the warm-up was not complete and due, or a warm-up day was VOID, at registration")
    view = {"protocol": pr, "universe": {"symbols": {s: None for s in cands},
                                         "clusters": plan["candidates"]["clusters"]}}
    wp = PV._panel(view, wrows, WARMUP_LAST)
    scr = CV.screen(wp["close"][:WARMUP_BARS], wp["qvol"][:WARMUP_BARS], wp["symbols"], wp["clusters"],
                    plan["config"]["screen"])
    ranked = [x["symbol"] for x in scr["ranking"]]
    n, b = plan["candidates"]["narrow"], plan["candidates"]["broad"]
    if scr["ranking"] != reg["screen"]["ranking"] or set(scr["excluded"]) != set(reg["screen"]["excluded"]):
        C["screen"].append("the warm-up screen does not reproduce the registered ranking and exclusions")
    if len(ranked) < GATE_DEFAULTS["min_screen_pairs"]:
        C["screen"].append(f"only {len(ranked)} pairs pass the warm-up screen (G3)")
    if reg["arms"]["narrow"]["symbols"] != ranked[:n] or reg["arms"]["broad"]["symbols"] != ranked[:b]:
        C["screen"].append("the arms are not the top-n and top-b of the warm-up ranking")
    members = sorted(reg["arms"]["broad"]["symbols"])
    hmiss = missing_days(series_spans(iled, MI.HOLDOUT, members), HOLDOUT_FIRST, last)
    hpend, hvoid = void_days(hmiss, ev_e["time"])
    claim = e.get("holdout", {})
    if hpend or claim.get("missing_days") != {s: (d.isoformat() if d else None) for s, d in hmiss.items()} or \
            claim.get("void_data") != hvoid or (e.get("status") == "VOID_DATA") is not bool(hvoid):
        C["void_data"].append("the VOID_DATA decision does not reproduce from the intake's holdout coverage")
    info["void_data"] = hvoid
    if e.get("status") == "VOID_DATA":
        if set(evf) != {"evaluation.json"}:
            C["void_data"].append("a VOID_DATA evaluation must hold no arm results")
        info["recalculated"] = not any(C.values())
        return C, info

    # ---- recalculation: the holdout bars, both arms, the tests
    gate = [k for k in HOLDOUT_GATE if C[k]]
    if hold_rec is None or gate:                     # the holdout is read only once every provenance check holds
        C["holdout_bars"].append(f"not read: every earlier check (lock, registration, approval, access, inputs, "
                                 f"warm-up, screen, VOID_DATA) must hold first (failed: {gate or ['holdout_access']})")
        return C, info
    try:
        hrows, hfps = read_segments(intake_state, MI.HOLDOUT, sorted(set(hold_rec["symbols"]) & set(members)),
                                    (HOLDOUT_FIRST, last), hold_rec, ledger=iled)
    except Unavailable as u:
        C["holdout_bars"].append(str(u))
        return C, info
    if hfps != {x: hold_rec["symbols"][x] for x in hfps}:
        C["holdout_bars"].append("the HOLDOUT fingerprints re-derived from the segments differ from the access record")
    rows = {s: wrows[s] + hrows.get(s, []) for s in members}
    pv = {"protocol": pr, "universe": {"symbols": {s: None for s in members},
                                       "clusters": plan["candidates"]["clusters"]}}
    p = PV._panel(pv, rows, last)
    start, end = WARMUP_BARS, WARMUP_BARS + pr["holdout_bars"]
    w = e.get("window", {})
    if (w.get("start_index"), w.get("end_index"), w.get("first_open_ms"), w.get("last_open_ms")) != (
            start, end, p["base_ms"] + start * DAY_MS, p["base_ms"] + (end - 1) * DAY_MS):
        C["window"].append("the evaluation window differs")
    c = {"fee": float(costs["fee_per_side"]), "y": float(costs["impact_y"]),
         "hs": np.array([costs["half_spread"][s] for s in p["symbols"]]),
         "sig": np.array([costs["sigma_daily"][s] for s in p["symbols"]]),
         "delist": float(costs["delist_exit_multiplier"])}
    regv = {"arms": reg["arms"]}
    mine, diag = {}, {}
    for arm in ARMS:
        mine[arm], free = PV.recompute_arm(p, plan, regv, arm, c, start, end)
        o = evf.get(f"{arm}.json", {})
        C[f"arm_{arm}"] = CV.mismatches({"series": o.get("series"), "metrics": o.get("metrics")}, mine[arm], arm)
        if o.get("symbols") != reg["arms"][arm]["symbols"] or e["arms"][arm]["metrics"] != o.get("metrics") or \
                e["arms"][arm]["series_sha256"] != sha256_bytes(json.dumps(o.get("series"), sort_keys=True).encode()):
            C[f"arm_{arm}"].append(f"{arm}: outcome and evaluation disagree")
        s = mine[arm]["series"]
        if free:
            C["costs"].append(f"{arm}: {free} traded bars cost nothing")
        if CV.mismatches(s["net"], (np.array(s["gross"]) - np.array(s["cost"])).tolist()):
            C["costs"].append(f"{arm}: net is not gross minus cost")
        cols = np.array([p["symbols"].index(x) for x in reg["arms"][arm]["symbols"]])
        tg = CV.targets(p, cols, start, end, plan["config"])
        nets, held = held_path(p, cols, tg, start, end, plan["config"]["risk"], c)
        if CV.mismatches(nets.tolist(), s["net"]):
            C["diagnostics"].append(f"{arm}: the held-pairs path does not reproduce the net series")
        diag[arm] = _effective(p, held, start)
    st = PV.recompute_paired(plan, mine)
    pri = e.get("primary", {})
    C["primary"] = CV.mismatches({"label": e.get("label"), "plabel": pri.get("label"), "paired": pri.get("paired"),
                                  "holm": pri.get("holm_adjusted")},
                                 {"label": LABELS[st["label"]], "plabel": LABELS[st["label"]], "paired": st["paired"],
                                  "holm": st["holm_adjusted"]}, "primary")
    # secondary: each arm vs buy and hold, mean net > 0, DSR over the cumulative registered-arm population
    pop = {}
    for psha, kinds in sorted(events.items()):
        for _ in kinds.get("REGISTERED", []):
            for arm in ARMS:
                pop[f"{psha}:{arm}"] = CV.moments(np.array(mine[arm]["series"]["net"])) if psha == plan_sha else None
    sec_mine = {}
    ok_pop = all(v is not None for v in pop.values()) and len(pop) >= 2
    if ok_pop:
        srs = np.array([v["sharpe"] for v in pop.values()])
        var = float(np.var(srs, ddof=1))
        ok_pop = var > 0
    alpha, bar = plan["config"]["test"]["holm_alpha"], GATE_DEFAULTS["dsr"]["bar"]
    for arm in ARMS:
        tid = f"{plan_sha}:{arm}"
        adj, vs = st["holm_adjusted"][f"{arm}_vs_baseline"], st["vs_baseline"][arm]
        dsr = None
        if ok_pop:
            bench = CV.sr0(len(pop), var)
            z, d = CV.dsr(pop[tid], bench)
            dsr = {"dsr": d, "z": z, "sr0": bench, "sharpe": pop[tid]["sharpe"], "n_trials": len(pop)}
        fails = {"holm": adj > alpha, "bootstrap": vs["ci_low"] <= 0,
                 "mean": mine[arm]["metrics"]["mean_net"] <= 0, "dsr": dsr is None or dsr["dsr"] < bar}
        sec_mine[arm] = {"vs_baseline": vs, "holm_adjusted_p": adj, "dsr": dsr, "met": not any(fails.values()),
                         "failed": sorted(k for k, v in fails.items() if v)}
    rec_sec = e.get("secondary", {})
    prefix = {"holm": "Holm-adjusted p", "bootstrap": "bootstrap lower bound", "mean": "mean net return",
              "dsr": "DSR"}
    for arm in ARMS:
        ra = rec_sec.get(arm, {})
        got_failed = sorted(k for k, pfx in prefix.items() if any(x.startswith(pfx) for x in ra.get("reasons", [])))
        C["secondary"] += CV.mismatches({k: ra.get(k) for k in ("vs_baseline", "holm_adjusted_p", "dsr", "met")} | {
            "failed": got_failed}, sec_mine[arm], f"secondary.{arm}")
    if e.get("dsr_population", {}).get("n_trials") != (len(pop) if ok_pop else None):
        C["secondary"].append("the DSR population size differs")
    rec_diag = e.get("diagnostics", {}).get("independent_positions", {})
    for arm in ARMS:
        C["diagnostics"] += CV.mismatches({k: rec_diag.get(arm, {}).get(k) for k in diag[arm]}, diag[arm],
                                          f"diagnostics.{arm}")
    info.update(recalculated=True, label=LABELS[st["label"]], secondary={a: v["met"] for a, v in sec_mine.items()})
    return C, info


def verify(plan_sha: str, intake_state: str, calibration_state: str, state_dir: str,
           expect_anchor_sha256: Optional[str], now=None) -> Dict[str, Any]:
    now = now or utcnow()
    base = {"command": "verify", "plan_sha256": plan_sha, "now": iso(now), "writes": "none (read-only)",
            "verifier_source_sha256": source_sha256("core/paper_access_verify.py"), "real_verification_gap": REAL_GAP,
            "not_recalculated": NOT_RECALCULATED}
    try:
        C, info = _verify(state_dir, plan_sha, expect_anchor_sha256, intake_state, calibration_state)
    except PC.Refusal as r:
        return {**base, "status": "REFUSED", "exit_code": EXIT_REFUSED, "stopped_before_dependent_reads": True,
                "problems": [PC._p(r.code, r.detail)]}
    except (CV.ValidationFailure, KeyError, TypeError, ValueError, AttributeError) as ex:
        C, info = {"recompute": [f"{ex.__class__.__name__}: {ex}"]}, {"recalculated": False}
    failed = sorted(k for k, v in C.items() if v)
    return {**base, "status": "REJECTED_MISMATCH" if failed else "VERIFIED",
            "exit_code": EXIT_REJECTED if failed else EXIT_OK, "failed_checks": failed,
            "checks": {k: {"kind": KIND.get(k, "recalculation"), "problems": v[:20]} for k, v in sorted(C.items())},
            "independently_recalculated": info.get("recalculated", False) and not failed,
            "recalculated_label": info.get("label"), "recalculated_secondary_met": info.get("secondary"),
            "recalculated_void_data": info.get("void_data"),
            "stopped_before_dependent_reads": info.get("stopped_before_dependent_reads", False), "problems": []}


def main(argv: Optional[List[str]] = None) -> int:
    ap = MI._Parser(prog="python -m core.paper_access_verify", description=__doc__.split("\n")[0])
    ap.add_argument("--state-dir", required=True, help="the two-phase paper-access state folder")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("verify", help="verify one two-phase evaluation (read-only)")
    p.add_argument("--plan", required=True)
    p.add_argument("--expect-anchor-sha256", required=True, help="ANCHOR.txt's SHA-256 from the external anchor")
    p.add_argument("--intake-state", required=True)
    p.add_argument("--calibration-state", required=True)
    a = ap.parse_args(argv)
    if a.cmd != "verify":
        ap.error("the only command is verify")
    out = verify(a.plan, a.intake_state, a.calibration_state, a.state_dir, a.expect_anchor_sha256)
    print(json.dumps(out, indent=1, sort_keys=True))
    return out["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
