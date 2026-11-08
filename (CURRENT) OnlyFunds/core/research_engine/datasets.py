"""Research datasets (RL1, synthetic-only slice): immutable segments, fingerprints, roles and a separate loader.

Layout inside the engine root (default ``state/research_engine/datasets/``; tests use temporary folders):
- ``<dataset id>/dataset.json``: the declaration, written once. It fixes the role, the single source (its full
  descriptor and fingerprint) and the evidence status. Declaring the same id again with anything different is
  refused.
- ``<dataset id>/seg-000001.csv`` and ``seg-000001.manifest.json``, then 000002, and so on: one immutable segment per
  ingest. Files are written once (RL0's atomic write-once) and never rewritten or deleted. Each manifest records
  the CSV's SHA-256, the row range, a quality summary and the SHA-256 of the previous manifest (the first one
  points at the declaration), so the segments form a chain.
- ``ingest_journal.jsonl``: append-only and hash-chained (RL0's scheme). It records every declaration, append and
  refusal. A failed ingest leaves the dataset DEGRADED: nothing is written and nothing is substituted.

**Fingerprint:** SHA-256 over the declaration hash and the ordered manifest hashes. Any change to any file changes
it, and the loader recomputes it.

**Roles** (mapping section 1.A and D-24):

| Role | Data | Loader may serve it for |
|---|---|---|
| SYNTHETIC | Generated data | `pipeline_test` and `development` only |
| EXPLORATION | Real data up to 2024-12-31, already examined | Defined, not enabled: needs a public adapter (D-14 / D-21) |
| CONSUMED | Real data from 2025-01-01 to the declared date, used as the final test | Never |
| CONFIRMATORY | Real data first ingested after a declared start date | Disabled: D-24 is not decided, and `CONFIRMATORY_START` is None |

Synthetic data is never eligible for `confirmatory_evidence` or `profitability_claim`; the loader refuses those
purposes and labels every frame it returns as ineligible.

**Loader checks:**
- the exact dataset id must exist; there is no fallback to another dataset;
- with ``expect_fingerprint``, the fingerprint must match;
- every file hash, the chain and the bars themselves are re-checked;
- with ``max_lag_bars``, the data must reach the last expected complete bar at ``now``.

Quality rules mirror ``core/history.py``: missing candles are reported, never filled. That module is not imported
here, because it brings in ``requests`` and the CoinEx client module.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from core.research_engine import datasource as DS
from core.research_engine import orchestrator as O
from core.research_engine.jobs import (GENESIS, OutputExists, canonical, digest_line, held_lock, iso, sha256_bytes,
                                       sha256_file, utcnow, write_once_bytes)

DATASETS_DIR = "datasets"
JOURNAL_FILE = "ingest_journal.jsonl"
LOCK_FILE = "datasets.lock"
DECLARATION_FILE = "dataset.json"
SCHEMA_VERSION = 1

SYNTHETIC, EXPLORATION, CONSUMED, CONFIRMATORY = "SYNTHETIC", "EXPLORATION", "CONSUMED", "CONFIRMATORY"
ROLES = (SYNTHETIC, EXPLORATION, CONSUMED, CONFIRMATORY)
EXPLORATION_END = "2024-12-31"
CONSUMED_FROM = "2025-01-01"          # = research/hypotheses.py FORBIDDEN_DATA_FROM (checked by a test)
CONFIRMATORY_START: Optional[str] = None  # D-24 not decided: no confirmatory data exists or may be loaded
ENABLED_ROLES = (SYNTHETIC,)            # real-data roles need a public adapter (D-14 / D-21) and, for CONFIRMATORY, D-24

PIPELINE_TEST, DEVELOPMENT, CONFIRMATORY_EVIDENCE, PROFITABILITY_CLAIM = (
    "pipeline_test", "development", "confirmatory_evidence", "profitability_claim")
PURPOSES = (PIPELINE_TEST, DEVELOPMENT, CONFIRMATORY_EVIDENCE, PROFITABILITY_CLAIM)
ROLE_PURPOSES = {SYNTHETIC: (PIPELINE_TEST, DEVELOPMENT), EXPLORATION: (DEVELOPMENT,), CONSUMED: (),
                 CONFIRMATORY: ()}
SYNTHETIC_EVIDENCE = ("INELIGIBLE: synthetic data. Never confirmatory evidence and never a basis for any "
                      "profitability or performance claim.")

DATASET_ID_RE = re.compile(r"^synthetic\.[a-z0-9][a-z0-9._-]{0,80}$")
CSV_HEADER = "created_at,open,high,low,close,volume"
SEG_RE = re.compile(r"^seg-(\d{6})\.(csv|manifest\.json)$")


# ------------------------------------------------------------------------------------- errors
class DatasetError(ValueError):
    """Base class: every refusal says why, and nothing is written or substituted."""


class RoleRefused(DatasetError):
    pass


class PurposeRefused(DatasetError):
    pass


class DatasetConflict(DatasetError):
    """An attempt to overwrite or redefine something that already exists."""


class SourceMismatch(DatasetError):
    """Data offered from a source other than the one the dataset declared (no substitution)."""


class MalformedData(DatasetError):
    pass


class IncompleteBar(MalformedData):
    pass


class SegmentOverlap(DatasetError):
    pass


class DatasetNotFound(DatasetError):
    pass


class DatasetIntegrityError(DatasetError):
    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


class FingerprintMismatch(DatasetError):
    pass


class DatasetStale(DatasetError):
    pass


# ------------------------------------------------------------------------------------- bar validation
def _num(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def validate_rows(rows: List[Dict[str, Any]], step_ms: int, now_ms: Optional[int],
                  prev_last_ms: Optional[int] = None) -> Dict[str, Any]:
    """Check completed OHLCV rows. Raises MalformedData / IncompleteBar / SegmentOverlap; returns a quality summary.
    Missing candles inside or before the segment are counted, never filled."""
    if not isinstance(rows, list) or not rows:
        raise MalformedData("a segment must contain at least one bar")
    keys = {"created_at", "open", "high", "low", "close", "volume"}
    last, missing = None, 0
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or set(r) != keys:
            raise MalformedData(f"bar {i}: columns must be exactly {sorted(keys)}")
        t = r["created_at"]
        if isinstance(t, bool) or not isinstance(t, int):
            raise MalformedData(f"bar {i}: created_at must be an integer (ms UTC)")
        if t % step_ms:
            raise MalformedData(f"bar {i}: created_at {t} is not on the interval grid")
        if last is not None:
            if t <= last:
                raise MalformedData(f"bar {i}: timestamps must strictly increase (duplicate or out of order)")
            missing += (t - last) // step_ms - 1
        last = t
        if not all(_num(r[k]) for k in ("open", "high", "low", "close", "volume")):
            raise MalformedData(f"bar {i}: prices and volume must be finite numbers")
        o, h, lo, c, v = r["open"], r["high"], r["low"], r["close"], r["volume"]
        if min(o, h, lo, c) <= 0 or v < 0:
            raise MalformedData(f"bar {i}: prices must be positive and volume non-negative")
        if h < max(o, c) or lo > min(o, c) or lo > h:
            raise MalformedData(f"bar {i}: high/low inconsistent with open/close")
        if now_ms is not None and t + step_ms > now_ms:
            raise IncompleteBar(f"bar {i}: candle opening at {t} is not complete at {now_ms}")
    first = rows[0]["created_at"]
    gap_before = 0
    if prev_last_ms is not None:
        if first <= prev_last_ms:
            raise SegmentOverlap(f"segment starts at {first}, not after the previous segment's last bar "
                                 f"{prev_last_ms}")
        gap_before = (first - prev_last_ms) // step_ms - 1
    return {"rows": len(rows), "first_open_ms": first, "last_open_ms": last, "missing_bars_inside": int(missing),
            "missing_bars_before": int(gap_before)}


def rows_to_csv(rows) -> bytes:
    lines = [CSV_HEADER] + [f"{r['created_at']},{r['open']!r},{r['high']!r},{r['low']!r},{r['close']!r},"
                            f"{r['volume']!r}" for r in rows]
    return ("\n".join(lines) + "\n").encode("ascii")


def csv_to_rows(data: bytes) -> List[Dict[str, Any]]:
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        raise MalformedData("segment file is not ASCII")
    lines = text.split("\n")
    if not lines or lines[0] != CSV_HEADER or lines[-1] != "":
        raise MalformedData("segment file header or final newline is wrong")
    rows = []
    for n, line in enumerate(lines[1:-1], 2):
        parts = line.split(",")
        if len(parts) != 6:
            raise MalformedData(f"segment line {n}: expected 6 fields")
        try:
            rows.append({"created_at": int(parts[0]), "open": float(parts[1]), "high": float(parts[2]),
                         "low": float(parts[3]), "close": float(parts[4]), "volume": float(parts[5])})
        except ValueError:
            raise MalformedData(f"segment line {n}: not a number")
    return rows


def _json_bytes(obj) -> bytes:
    return (json.dumps(json.loads(canonical(obj)), indent=1, sort_keys=True) + "\n").encode("utf-8")


def _ms(now: datetime) -> int:
    return int(round(now.timestamp() * 1000))


# ------------------------------------------------------------------------------------- loaded result
@dataclass
class LoadedDataset:
    frame: pd.DataFrame
    dataset_id: str
    fingerprint: str
    role: str
    purpose: str
    synthetic: bool
    evidence: str
    confirmatory_eligible: bool = False
    claims_eligible: bool = False
    last_open_ms: Optional[int] = None
    lag_bars: Optional[int] = None
    segments: int = 0
    notes: List[str] = field(default_factory=list)


# ------------------------------------------------------------------------------------- the store
class DatasetStore:
    def __init__(self, engine_root: Optional[str] = None, lock_timeout: float = 30.0):
        self.engine_root = os.path.abspath(engine_root or O.default_root())
        self.dir = os.path.join(self.engine_root, DATASETS_DIR)
        self.journal_path = os.path.join(self.dir, JOURNAL_FILE)
        self.lock_path = os.path.join(self.dir, LOCK_FILE)
        self.lock_timeout = lock_timeout

    # ----- paths
    def _ds(self, dataset_id: str) -> str:
        if not isinstance(dataset_id, str) or not DATASET_ID_RE.match(dataset_id):
            raise DatasetError("dataset ids must match 'synthetic.<name>' (lower case, digits, . _ -)")
        return os.path.join(self.dir, dataset_id)

    def _seg(self, dataset_id: str, seq: int, ext: str) -> str:
        return os.path.join(self._ds(dataset_id), f"seg-{seq:06d}.{ext}")

    # ----- journal
    def _journal(self, event: str, now, **data) -> None:
        os.makedirs(self.dir, exist_ok=True)
        head = GENESIS
        if os.path.exists(self.journal_path):
            with open(self.journal_path, "rb") as f:
                lines = f.read().decode("utf-8").split("\n")
            if lines and lines[-1] == "":
                lines.pop()
            if lines:
                head = digest_line(lines[-1])
        line = canonical({"time": iso(now), "event": event, **data, "prev_sha256": head})
        with open(self.journal_path, "ab") as f:
            f.write((line + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())

    def journal(self) -> List[Dict[str, Any]]:
        if not os.path.exists(self.journal_path):
            return []
        with open(self.journal_path, "rb") as f:
            lines = f.read().decode("utf-8").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        out, prev = [], GENESIS
        for i, line in enumerate(lines, 1):
            e = json.loads(line)
            if e.get("prev_sha256") != prev:
                raise DatasetIntegrityError([f"{JOURNAL_FILE} line {i}: chain broken"])
            prev = digest_line(line)
            out.append(e)
        return out

    def _refuse(self, exc: DatasetError, dataset_id, now, action: str):
        try:
            with held_lock(self.lock_path, self.lock_timeout):
                self._journal("REFUSED", now, dataset_id=dataset_id, action=action, error=exc.__class__.__name__,
                              reason=str(exc)[:500])
        except Exception:
            pass
        raise exc

    # ----- declaration
    def _read_declaration(self, dataset_id: str) -> Dict[str, Any]:
        path = os.path.join(self._ds(dataset_id), DECLARATION_FILE)
        if not os.path.lexists(path):
            raise DatasetNotFound(f"dataset {dataset_id} does not exist (no other dataset is substituted)")
        try:
            with open(path, "rb") as f:
                decl = json.loads(f.read().decode("utf-8"))
        except (OSError, ValueError):
            raise DatasetIntegrityError([f"{dataset_id}: declaration unreadable"])
        if not isinstance(decl, dict) or decl.get("dataset_id") != dataset_id or decl.get("role") not in ROLES:
            raise DatasetIntegrityError([f"{dataset_id}: declaration is not valid"])
        return decl

    def declare(self, dataset_id: str, source, role: str = SYNTHETIC, now=None) -> Dict[str, Any]:
        now = now or utcnow()
        self._ds(dataset_id)
        try:
            if role not in ROLES:
                raise RoleRefused(f"unknown role {role!r}; roles are {list(ROLES)}")
            if role not in ENABLED_ROLES:
                need = ("D-24 (confirmatory-data rule) and a public adapter (D-14 / D-21)" if role == CONFIRMATORY
                        else "never loadable" if role == CONSUMED else "a public adapter (D-14 / D-21)")
                raise RoleRefused(f"role {role} is not enabled in RL1 (needs {need})")
            if getattr(source, "kind", None) != "synthetic" or not isinstance(source, DS.SyntheticSource):
                raise RoleRefused("only the synthetic source exists in RL1; no public adapter is available")
            if role != SYNTHETIC:
                raise RoleRefused("synthetic data can only have the SYNTHETIC role")
        except DatasetError as e:
            self._refuse(e, dataset_id, now, "declare")
        decl = {"schema": SCHEMA_VERSION, "dataset_id": dataset_id, "role": role, "synthetic": True,
                "source": source.descriptor(), "source_fingerprint": source.fingerprint,
                "interval": source.interval, "step_ms": source.step_ms, "symbol": source.symbol,
                "evidence": SYNTHETIC_EVIDENCE, "eligible_purposes": list(ROLE_PURPOSES[role]),
                "confirmatory_eligible": False, "claims_eligible": False,
                "numpy_version": np.__version__}
        path = os.path.join(self._ds(dataset_id), DECLARATION_FILE)
        os.makedirs(self.dir, exist_ok=True)
        with held_lock(self.lock_path, self.lock_timeout):
            if os.path.lexists(path):
                existing = self._read_declaration(dataset_id)
                ignore = ("declared_at", "numpy_version")
                same = ({k: v for k, v in existing.items() if k not in ignore}
                        == {k: v for k, v in json.loads(canonical(decl)).items() if k not in ignore})
                if not same:
                    err = DatasetConflict(f"dataset {dataset_id} already exists with a different declaration; "
                                          "it is never overwritten (use a new dataset id)")
                    self._journal("REFUSED", now, dataset_id=dataset_id, action="declare",
                                  error=err.__class__.__name__, reason=str(err))
                    raise err
                return existing
            decl["declared_at"] = iso(now)
            write_once_bytes(path, _json_bytes(decl))
            self._journal("DECLARED", now, dataset_id=dataset_id, role=role,
                          source_fingerprint=source.fingerprint)
        return self._read_declaration(dataset_id)

    # ----- segments
    def _scan(self, dataset_id: str):
        """(manifests in order, problems, notes), verifying files, hashes and the chain."""
        d = self._ds(dataset_id)
        decl_path = os.path.join(d, DECLARATION_FILE)
        problems, notes, manifests = [], [], []
        try:
            decl_sha = sha256_file(decl_path)
        except OSError:
            return [], [f"{dataset_id}: declaration unreadable"], []
        seen_csv, seen_man = set(), set()
        for fn in sorted(os.listdir(d)):
            if fn == DECLARATION_FILE or fn.endswith(".tmp"):
                continue
            m = SEG_RE.match(fn)
            if not m:
                problems.append(f"{dataset_id}: unexpected file {fn}")
                continue
            (seen_csv if m.group(2) == "csv" else seen_man).add(int(m.group(1)))
        if seen_man and sorted(seen_man) != list(range(1, max(seen_man) + 1)):
            problems.append(f"{dataset_id}: segment manifests are not numbered 1..n (one was removed or added)")
        for seq in sorted(seen_csv - seen_man):
            if seq == (max(seen_man) if seen_man else 0) + 1:
                notes.append(f"{dataset_id}: segment {seq} file without manifest (interrupted ingest); "
                             "it is reused or refused on the next ingest")
            else:
                problems.append(f"{dataset_id}: segment {seq} data file has no manifest")
        prev_sha, prev_last = decl_sha, None
        for seq in sorted(seen_man):
            mpath = self._seg(dataset_id, seq, "manifest.json")
            try:
                with open(mpath, "rb") as f:
                    raw = f.read()
                man = json.loads(raw.decode("utf-8"))
            except (OSError, ValueError):
                problems.append(f"{dataset_id}: segment {seq} manifest unreadable")
                break
            if man.get("seq") != seq or man.get("dataset_id") != dataset_id:
                problems.append(f"{dataset_id}: segment {seq} manifest does not describe this segment")
                break
            if man.get("prev_manifest_sha256") != prev_sha:
                problems.append(f"{dataset_id}: segment {seq} chain broken (prev_manifest_sha256 mismatch)")
                break
            cpath = self._seg(dataset_id, seq, "csv")
            if seq not in seen_csv:
                problems.append(f"{dataset_id}: segment {seq} data file is missing")
                break
            with open(cpath, "rb") as f:
                data = f.read()
            if sha256_bytes(data) != man.get("csv_sha256"):
                problems.append(f"{dataset_id}: segment {seq} data does not match its recorded hash")
                break
            man["_sha256"] = sha256_bytes(raw)
            man["_data"] = data
            manifests.append(man)
            prev_sha = man["_sha256"]
            prev_last = man.get("last_open_ms")
        _ = prev_last
        return manifests, problems, notes

    def append_segment(self, dataset_id: str, source, start_index: int, count: int, now=None) -> Dict[str, Any]:
        """Append bars ``start_index .. start_index+count-1`` from the declared source as a new immutable segment.
        Re-running the same append (for example after a crash) returns the existing segment and writes nothing."""
        now = now or utcnow()
        try:
            decl = self._read_declaration(dataset_id)
            if getattr(source, "fingerprint", None) != decl["source_fingerprint"]:
                raise SourceMismatch(f"dataset {dataset_id} was declared with source {decl['source_fingerprint'][:12]}"
                                     f"…; data from another source is refused (no substitution)")
            for name, v in (("start_index", start_index), ("count", count)):
                if isinstance(v, bool) or not isinstance(v, int) or v < 0 or (name == "count" and v == 0):
                    raise DatasetError(f"{name} must be a {'positive' if name == 'count' else 'non-negative'} integer")
        except DatasetError as e:
            self._refuse(e, dataset_id, now, "append")
        with held_lock(self.lock_path, self.lock_timeout):
            try:
                return self._append_locked(dataset_id, decl, source, start_index, count, now)
            except DatasetError as e:
                self._journal("REFUSED", now, dataset_id=dataset_id, action="append",
                              error=e.__class__.__name__, reason=str(e)[:500], start_index=start_index, count=count)
                raise

    def _append_locked(self, dataset_id, decl, source, start_index, count, now):
        v = self.verify(dataset_id)  # the full check the loader uses: hashes, chain and every bar
        if not v["ok"]:
            raise DatasetIntegrityError(v["problems"])
        manifests = v["_manifests"]
        next_index = manifests[-1]["end_index"] if manifests else 0
        if start_index < next_index:
            for man in manifests:
                if man["start_index"] == start_index and man["end_index"] == start_index + count:
                    if sha256_bytes(rows_to_csv(source.bars(start_index, count))) != man["csv_sha256"]:
                        raise DatasetConflict(f"segment {man['seq']} exists with different bars; "
                                              "it is never overwritten")
                    return self._public(man)
            raise SegmentOverlap(f"bars from index {start_index} overlap existing segments (next index is "
                                 f"{next_index}); segments are never rewritten")
        if start_index > next_index:
            raise DatasetError(f"synthetic segments must be contiguous: next index is {next_index}, "
                               f"not {start_index}")
        rows = source.bars(start_index, count)
        prev_last = manifests[-1]["last_open_ms"] if manifests else None
        quality = validate_rows(rows, decl["step_ms"], _ms(now), prev_last)
        data = rows_to_csv(rows)
        seq = len(manifests) + 1
        cpath = self._seg(dataset_id, seq, "csv")
        if os.path.lexists(cpath):  # left by an interrupted ingest
            if sha256_file(cpath) != sha256_bytes(data):
                raise DatasetConflict(f"segment {seq} data file from an interrupted ingest differs from the "
                                      "regenerated bars; it is not overwritten")
        else:
            try:
                write_once_bytes(cpath, data)
            except OutputExists:
                raise DatasetConflict(f"segment {seq} data file appeared concurrently; not overwritten")
        prev_sha = manifests[-1]["_sha256"] if manifests else sha256_file(
            os.path.join(self._ds(dataset_id), DECLARATION_FILE))
        man = {"schema": SCHEMA_VERSION, "dataset_id": dataset_id, "seq": seq, "start_index": start_index,
               "end_index": start_index + count, "csv_file": os.path.basename(cpath),
               "csv_sha256": sha256_bytes(data), "source_fingerprint": decl["source_fingerprint"],
               "prev_manifest_sha256": prev_sha, "quality": quality, "rows": quality["rows"],
               "first_open_ms": quality["first_open_ms"], "last_open_ms": quality["last_open_ms"],
               "ingested_at": iso(now)}
        write_once_bytes(self._seg(dataset_id, seq, "manifest.json"), _json_bytes(man))
        self._journal("APPENDED", now, dataset_id=dataset_id, seq=seq, rows=quality["rows"],
                      csv_sha256=man["csv_sha256"])
        return self._public(dict(man, _sha256=sha256_file(self._seg(dataset_id, seq, "manifest.json"))))

    @staticmethod
    def _public(man) -> Dict[str, Any]:
        return {k: v for k, v in man.items() if not k.startswith("_")}

    # ----- verification and fingerprint
    def verify(self, dataset_id: str) -> Dict[str, Any]:
        """Read-only. Re-checks the declaration, every file hash, the chain and every bar."""
        try:
            decl = self._read_declaration(dataset_id)
        except DatasetNotFound:
            raise
        except DatasetIntegrityError as e:
            return {"ok": False, "problems": e.problems, "notes": [], "fingerprint": None}
        manifests, problems, notes = self._scan(dataset_id)
        prev_last = None
        if not problems:
            for man in manifests:
                try:
                    rows = csv_to_rows(man["_data"])
                    q = validate_rows(rows, decl["step_ms"], None, prev_last)
                    if (q["rows"], q["first_open_ms"], q["last_open_ms"]) != (
                            man["rows"], man["first_open_ms"], man["last_open_ms"]):
                        raise MalformedData("bars do not match the manifest")
                except DatasetError as e:
                    problems.append(f"{dataset_id}: segment {man['seq']}: {e}")
                    break
                prev_last = q["last_open_ms"]
        decl_sha = sha256_file(os.path.join(self._ds(dataset_id), DECLARATION_FILE))
        fp = sha256_bytes(canonical({"declaration_sha256": decl_sha,
                                     "segments": [m["_sha256"] for m in manifests]}).encode()) if not problems else None
        return {"ok": not problems, "problems": problems, "notes": notes, "fingerprint": fp,
                "segments": len(manifests), "rows": sum(m["rows"] for m in manifests),
                "last_open_ms": manifests[-1]["last_open_ms"] if manifests else None, "_manifests": manifests,
                "_declaration": decl}

    def fingerprint(self, dataset_id: str) -> Optional[str]:
        return self.verify(dataset_id)["fingerprint"]

    # ----- the loader
    def load(self, dataset_id: str, purpose: str, now=None, max_lag_bars: Optional[int] = None,
             expect_fingerprint: Optional[str] = None) -> LoadedDataset:
        if purpose not in PURPOSES:
            raise PurposeRefused(f"unknown purpose {purpose!r}; purposes are {list(PURPOSES)}")
        v = self.verify(dataset_id)
        if not v["ok"]:
            raise DatasetIntegrityError(v["problems"])
        decl = v["_declaration"]
        role = decl["role"]
        if purpose not in ROLE_PURPOSES.get(role, ()) or role not in ENABLED_ROLES:
            why = (SYNTHETIC_EVIDENCE if role == SYNTHETIC else f"role {role} may not be used for {purpose}")
            raise PurposeRefused(f"{dataset_id} ({role}) refused for {purpose}: {why}")
        if expect_fingerprint is not None and expect_fingerprint != v["fingerprint"]:
            raise FingerprintMismatch(f"{dataset_id} fingerprint {v['fingerprint'][:12]}… is not the expected "
                                      f"{str(expect_fingerprint)[:12]}…; no other data is substituted")
        if not v["segments"]:
            raise DatasetError(f"{dataset_id} has no segments yet")
        step = decl["step_ms"]
        lag = None
        if max_lag_bars is not None:
            if now is None:
                raise DatasetError("a freshness check needs 'now'")
            if isinstance(max_lag_bars, bool) or not isinstance(max_lag_bars, int) or max_lag_bars < 0:
                raise DatasetError("max_lag_bars must be a non-negative integer")
            expected_last = (_ms(now) // step) * step - step
            lag = (expected_last - v["last_open_ms"]) // step
            if lag < 0:
                raise DatasetIntegrityError([f"{dataset_id}: last bar {v['last_open_ms']} is not complete at "
                                             f"{iso(now)}"])
            if lag > max_lag_bars:
                raise DatasetStale(f"{dataset_id} is stale: {lag} bars behind the last complete bar at "
                                   f"{iso(now)} (allowed {max_lag_bars})")
        rows = [r for man in v["_manifests"] for r in csv_to_rows(man["_data"])]
        frame = pd.DataFrame({"created_at": [r["created_at"] for r in rows],
                              "Open": [r["open"] for r in rows], "High": [r["high"] for r in rows],
                              "Low": [r["low"] for r in rows], "Close": [r["close"] for r in rows],
                              "Volume": [r["volume"] for r in rows]})
        frame.insert(0, "timestamp", pd.to_datetime(frame["created_at"], unit="ms", utc=True))
        prov = {"dataset_id": dataset_id, "fingerprint": v["fingerprint"], "role": role, "purpose": purpose,
                "synthetic": bool(decl.get("synthetic")), "evidence": decl["evidence"],
                "confirmatory_eligible": False, "claims_eligible": False,
                "source_fingerprint": decl["source_fingerprint"]}
        frame.attrs["dataset"] = prov
        return LoadedDataset(frame=frame, dataset_id=dataset_id, fingerprint=v["fingerprint"], role=role,
                             purpose=purpose, synthetic=prov["synthetic"], evidence=decl["evidence"],
                             last_open_ms=v["last_open_ms"], lag_bars=lag, segments=v["segments"],
                             notes=v["notes"])

    # ----- status (read-only)
    def status(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"root": self.dir, "datasets": {}}
        if not os.path.isdir(self.dir):
            return out
        journal = self.journal()
        for name in sorted(os.listdir(self.dir)):
            if not os.path.isdir(os.path.join(self.dir, name)) or not DATASET_ID_RE.match(name):
                continue
            v = self.verify(name)
            events = [e for e in journal if e.get("dataset_id") == name and e["event"] in ("APPENDED", "REFUSED")]
            last = events[-1] if events else None
            degraded = bool(last and last["event"] == "REFUSED" and last.get("action") == "append")
            out["datasets"][name] = {"ok": v["ok"], "problems": v["problems"], "fingerprint": v["fingerprint"],
                                     "segments": v.get("segments", 0), "rows": v.get("rows", 0),
                                     "state": "INTEGRITY_FAILURE" if not v["ok"] else
                                     "DEGRADED" if degraded else "OK",
                                     "last_failure": last.get("reason") if degraded else None}
        return out


def ingest_handler(store: DatasetStore, sources: Dict[str, Any]):
    """An RL0 job handler (pass it to ``Orchestrator(handlers={"INGEST_SYNTHETIC": ...})``; RL0's files are not
    changed). Job params: ``dataset_id``, ``start_index``, ``count``. A retried job finds its segment already written
    and returns the same payload without writing anything."""
    def handler(ctx):
        p = ctx.params
        man = store.append_segment(p["dataset_id"], sources[p["dataset_id"]], p["start_index"], p["count"],
                                   now=ctx.now())
        return {"dataset_id": man["dataset_id"], "seq": man["seq"], "rows": man["rows"],
                "csv_sha256": man["csv_sha256"], "last_open_ms": man["last_open_ms"]}
    return handler
