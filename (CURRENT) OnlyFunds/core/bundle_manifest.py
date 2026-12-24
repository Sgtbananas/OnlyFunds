"""Offline bundle-manifest builder for manually downloaded daily spot kline archives (paper-test preparation, P2).

**What it does:** scans a bundle folder that an operator filled by hand with daily ``1d`` archives and their
published ``.CHECKSUM`` files, checks every file, and writes the bundle's ``INTAKE_MANIFEST.json`` in the paper-test
intake's manifest format (``of2.intake_manifest.v1``). It never fetches anything: no network code, credentials,
exchange client, scheduler or LLM. Stdlib only; it imports nothing from the application.

**Contract:** the constants below copy the intake's manifest contract (schema, source id, operator statement, path
patterns, size limits, role windows). A test asserts they still equal the intake's, so a drift fails the tests. The
intake stays the only gate: after building, run the intake's ``preflight`` on the bundle, then ``import``.

**Checks** (any problem rejects the whole bundle and writes nothing):
- layout: only ``<SYMBOL>/<SYMBOL>-1d-<YYYY-MM-DD>.zip`` and ``.zip.CHECKSUM`` (plus the manifest itself); no other
  file or folder, no links, nothing larger than the intake's limits; monthly archives are refused (pending D-P1);
- pairing: every archive has its checksum file and every checksum file its archive;
- checksum: one line ``<sha256>  <archive name>`` naming this archive, equal to the archive's SHA-256;
- archive: a zip with exactly one unencrypted member ``<SYMBOL>-1d-<date>.csv`` whose data is read in full:
  intact (CRC-32), within the size limit and as long as its header says (the bar itself is parsed by the intake);
- dates: real calendar dates in the requested role's window (CONSUMED is never accepted; WARMUP and HOLDOUT only
  once eligible), no gaps per symbol, the same archive bytes never used twice;
- provenance: ``retrieved_at`` has a time zone, is not in the future and is after the last bar closed;
  ``retrieved_by`` is named; ``archive_base_url`` is the public archive's address.

**Writing:** the manifest is deterministic (sorted, canonical JSON) and written once, through a temporary file and
an exclusive link. A repeat with the same inputs is ``ALREADY_BUILT`` and writes nothing; an existing manifest with
different bytes is never overwritten (``MANIFEST_EXISTS``). ``--dry-run`` and ``verify`` write nothing.

Command line (manual only):

    python -m core.bundle_manifest build  --bundle B --role EXPLORATION --retrieved-by NAME --retrieved-at ISO
                                          [--archive-base-url URL] [--dry-run]
    python -m core.bundle_manifest verify --bundle B

**Exit codes:** 0 built, already built, dry run passed or verified; 2 rejected or mismatch; 15 refused (unsafe
bundle folder or a usage error).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import re
import stat
import sys
import time
import zipfile
import zlib
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOL = {"id": "of2.bundle_manifest", "version": 1}

# ---- the intake's manifest contract (asserted equal to the intake's constants by the tests)
MANIFEST_SCHEMA = "of2.intake_manifest.v1"
MANIFEST_NAME = "INTAKE_MANIFEST.json"
SOURCE_ID = "binance_spot_public_archive_daily_klines"
OPERATOR_STATEMENT = "I supplied these files exactly as downloaded; none was edited."
ARCHIVE_URL_PREFIX = "https://data.binance.vision/"
DEFAULT_BASE_URL = "https://data.binance.vision/data/spot/daily/klines/"
MAX_MANIFEST_BYTES = 64 << 20
MAX_ARCHIVE_BYTES = 1 << 20
MAX_MEMBER_BYTES = 64 << 10
MAX_CHECKSUM_BYTES = 4096
MAX_FILES = 100_000
SYMBOL_RE = re.compile(r"^[A-Z0-9]{1,26}USDT$")
ARCHIVE_PATH_RE = re.compile(r"^(?P<sym>[A-Z0-9]{1,30})/(?P=sym)-1d-(?P<day>\d{4}-\d{2}-\d{2})\.zip$")
CHECKSUM_RE = re.compile(r"([0-9a-fA-F]{64}) [ *]([^\r\n]+)(?:\r?\n)?")
MONTHLY_RE = re.compile(r"^[A-Za-z0-9]+-1d-\d{4}-\d{2}\.zip(\.CHECKSUM)?$")
EXPLORATION, CONSUMED, WARMUP, HOLDOUT = "EXPLORATION", "CONSUMED", "WARMUP", "HOLDOUT"
IMPORTABLE_ROLES = (EXPLORATION, WARMUP, HOLDOUT)
EXPLORATION_LAST = date(2024, 12, 31)
CONSUMED_FIRST = date(2025, 1, 1)
FRESH_FIRST = date(2027, 1, 1)
WARMUP_LAST = date(2027, 4, 30)
HOLDOUT_FIRST = date(2027, 5, 1)
FRESH_FROM_DT = datetime(2027, 1, 1, tzinfo=timezone.utc)
HOLDOUT_FROM_DT = datetime(2027, 5, 1, tzinfo=timezone.utc)

PARTIAL_NAME = "." + MANIFEST_NAME + ".partial"
EXIT_OK, EXIT_REJECTED, EXIT_REFUSED = 0, 2, 15


def role_of(day: date) -> str:
    if day <= EXPLORATION_LAST:
        return EXPLORATION
    if day < FRESH_FIRST:
        return CONSUMED
    return WARMUP if day <= WARMUP_LAST else HOLDOUT


def _p(code: str, detail: str, file: Optional[str] = None) -> Dict[str, str]:
    out = {"code": code, "detail": detail}
    if file is not None:
        out["file"] = file
    return out


def _sorted(problems: List[Dict[str, str]]) -> List[Dict[str, str]]:
    uniq = {json.dumps(p, sort_keys=True): p for p in problems}
    return [uniq[k] for k in sorted(uniq, key=lambda k: (uniq[k].get("file", ""), uniq[k]["code"], k))]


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


class _UnsafeFile(ValueError):
    """A link or a non-regular file where a regular file is expected."""


class _TooLarge(ValueError):
    """A file over its size limit."""


def _read_regular(path: str, limit: int) -> bytes:
    if _is_link(path):
        raise _UnsafeFile("is a link")
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        raise _UnsafeFile("is not a regular file")
    if st.st_size > limit:
        raise _TooLarge(f"is larger than {limit} bytes")
    with open(path, "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise _TooLarge(f"is larger than {limit} bytes")
    return data


def _parse_iso(text: Any) -> Optional[datetime]:
    if not isinstance(text, str):
        return None
    try:
        dt = datetime.fromisoformat(text)   # the intake's parser: an explicit offset such as +00:00, not "Z"
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else None


def manifest_bytes(manifest: Dict[str, Any]) -> bytes:
    return (json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")


# ===================================================================================== scanning
def _scan(bundle: str) -> Tuple[Dict[Tuple[str, str], Dict[str, str]], List[Dict[str, str]], bool, bool]:
    """Walk the bundle. Returns ({(symbol, date): {archive, checksum}}, problems, manifest present, partial present)."""
    pairs: Dict[Tuple[str, str], Dict[str, str]] = {}
    P: List[Dict[str, str]] = []
    has_manifest = has_partial = False

    def unreadable(err: OSError) -> None:
        # os.walk skips a folder it cannot list unless told otherwise; its symbol would then be missing without a word.
        rel = os.path.relpath(err.filename or bundle, bundle).replace(os.sep, "/")
        P.append(_p("UNREADABLE", f"the folder cannot be listed ({err.__class__.__name__}: {err.strerror or err})", rel))

    for d, dirs, files in os.walk(bundle, onerror=unreadable, followlinks=False):
        rel_dir = os.path.relpath(d, bundle).replace(os.sep, "/")
        depth = 0 if rel_dir == "." else rel_dir.count("/") + 1
        for name in sorted(dirs):
            rel = name if depth == 0 else f"{rel_dir}/{name}"
            if _is_link(os.path.join(d, name)):
                P.append(_p("UNSAFE_PATH", "a folder in the bundle is a link", rel))
            elif depth >= 1:
                P.append(_p("UNEXPECTED_FILE", "symbol folders may not contain folders", rel))
            elif not SYMBOL_RE.fullmatch(name):
                P.append(_p("UNEXPECTED_FILE", "a top-level folder must be an upper-case USDT pair symbol", rel))
        dirs[:] = [x for x in dirs if depth == 0 and not _is_link(os.path.join(d, x)) and SYMBOL_RE.fullmatch(x)]
        for name in sorted(files):
            rel = name if depth == 0 else f"{rel_dir}/{name}"
            if _is_link(os.path.join(d, name)):
                P.append(_p("UNSAFE_PATH", "a file in the bundle is a link", rel))
                continue
            if depth == 0:
                if name == MANIFEST_NAME:
                    has_manifest = True
                elif name == PARTIAL_NAME:
                    has_partial = True
                else:
                    P.append(_p("UNEXPECTED_FILE", "only symbol folders and the manifest belong at the top level",
                                rel))
                continue
            if MONTHLY_RE.fullmatch(name):
                P.append(_p("MONTHLY_PENDING", "monthly archives are not supported (decision D-P1 pending)", rel))
                continue
            is_ck = name.endswith(".zip.CHECKSUM")
            arch = rel[: -len(".CHECKSUM")] if is_ck else rel
            m = ARCHIVE_PATH_RE.fullmatch(arch)
            if not m or m.group("sym") != rel_dir or not (is_ck or name.endswith(".zip")):
                P.append(_p("UNEXPECTED_FILE", "expected '<SYMBOL>/<SYMBOL>-1d-<YYYY-MM-DD>.zip' or its "
                            "'.zip.CHECKSUM' (exact case)", rel))
                continue
            key = (m.group("sym"), m.group("day"))
            pairs.setdefault(key, {})["checksum" if is_ck else "archive"] = rel
    return pairs, P, has_manifest, has_partial


def _check_zip(data: bytes, member: str, rel: str) -> List[Dict[str, str]]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
        infos = zf.infolist()
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, ValueError, EOFError) as e:
        return [_p("ARCHIVE_MALFORMED", f"not a readable zip archive ({e.__class__.__name__})", rel)]
    if len(infos) != 1:
        return [_p("ARCHIVE_MALFORMED", f"expected exactly one member, found {len(infos)}", rel)]
    info = infos[0]
    if info.filename != member or info.is_dir():
        return [_p("ARCHIVE_MALFORMED", f"the member must be {member!r}, not {info.filename!r}", rel)]
    if info.flag_bits & 0x1:
        return [_p("ARCHIVE_MALFORMED", "the member is encrypted", rel)]
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        return [_p("ARCHIVE_MALFORMED", "unsupported compression", rel)]
    if info.file_size > MAX_MEMBER_BYTES:
        return [_p("ARCHIVE_MALFORMED", f"the member is larger than {MAX_MEMBER_BYTES} bytes", rel)]
    # zipfile cuts the data off at the declared size, which would hide a longer stream. Reading through a copy with a
    # larger size shows the real length and checks the CRC over all of it; the read itself stays bounded.
    probe = copy.copy(info)
    probe.file_size = 2 * MAX_MEMBER_BYTES
    try:
        with zf.open(probe) as f:
            size = len(f.read(MAX_MEMBER_BYTES + 1))
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, OSError, ValueError, EOFError, RuntimeError) as e:
        return [_p("ARCHIVE_MALFORMED", f"the member {member!r} cannot be read ({e.__class__.__name__}: {e})", rel)]
    if size > MAX_MEMBER_BYTES:
        return [_p("ARCHIVE_MALFORMED", f"the member decompresses to more than {MAX_MEMBER_BYTES} bytes, but its "
                   f"header says {info.file_size}", rel)]
    if size != info.file_size:
        return [_p("ARCHIVE_MALFORMED", f"the member holds {size} bytes, but its header says {info.file_size}", rel)]
    return []


def _check_checksum(data: bytes, archive_name: str, archive_sha: str, rel: str) -> List[Dict[str, str]]:
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        return [_p("CHECKSUM_FILE_MALFORMED", "not ASCII", rel)]
    m = CHECKSUM_RE.fullmatch(text)
    if not m:
        return [_p("CHECKSUM_FILE_MALFORMED", "expected one line '<sha256>  <archive name>'", rel)]
    if m.group(2) != archive_name:
        return [_p("CHECKSUM_FILE_MALFORMED", f"names {m.group(2)!r}, not {archive_name!r}", rel)]
    if m.group(1).lower() != archive_sha:
        return [_p("CHECKSUM_MISMATCH", "the archive's SHA-256 differs from its published checksum", rel)]
    return []


def _refuse_bundle(bundle: str) -> Optional[Dict[str, str]]:
    if _is_link(bundle) or not os.path.isdir(bundle):
        return _p("UNSAFE_PATH", "the bundle must be an existing real folder, not a link")
    if _within(bundle, APP_ROOT) or _within(APP_ROOT, bundle):
        return _p("UNSAFE_PATH", "the bundle may not be inside the application folder (downloads stay outside the "
                  "repository) or contain it")
    return None


def evaluate(bundle: str, role: str, retrieved_by: str, retrieved_at: str, archive_base_url: str,
             now: datetime) -> Dict[str, Any]:
    """Check the bundle and compose its manifest. Writes nothing."""
    t0 = time.perf_counter()
    P: List[Dict[str, str]] = []
    if role == CONSUMED:
        P.append(_p("ROLE_CONSUMED", "CONSUMED data (2025-01-01 to 2026-12-31) is never imported"))
    elif role not in IMPORTABLE_ROLES:
        P.append(_p("USAGE", f"role must be one of {list(IMPORTABLE_ROLES)}"))
    if role in (WARMUP, HOLDOUT) and now < FRESH_FROM_DT:
        P.append(_p("NOT_YET_ELIGIBLE", "fresh data (WARMUP, HOLDOUT) is eligible only from 2027-01-01T00:00Z"))
    if role == HOLDOUT and now < HOLDOUT_FROM_DT:
        P.append(_p("NOT_YET_ELIGIBLE", "HOLDOUT data is eligible only from 2027-05-01T00:00Z"))
    if not isinstance(retrieved_by, str) or not retrieved_by.strip() or len(retrieved_by) > 200:
        P.append(_p("PROVENANCE", "retrieved_by must name who downloaded the files (at most 200 characters)"))
    if not isinstance(archive_base_url, str) or not archive_base_url.startswith(ARCHIVE_URL_PREFIX):
        P.append(_p("PROVENANCE", f"archive_base_url must start with {ARCHIVE_URL_PREFIX}"))
    retrieved = _parse_iso(retrieved_at)
    if retrieved is None:
        P.append(_p("PROVENANCE", "retrieved_at must be an ISO time with a time zone"))
    elif retrieved > now:
        P.append(_p("PROVENANCE", "retrieved_at is in the future"))
    pairs, sp, has_manifest, has_partial = _scan(bundle)
    P += sp
    t_scan = time.perf_counter()
    entries, seen_sha, by_sym, nbytes = [], {}, {}, 0
    if not pairs and not sp:
        P.append(_p("EMPTY_BUNDLE", "no daily archives found"))
    if len(pairs) > MAX_FILES:
        P.append(_p("TOO_MANY_FILES", f"{len(pairs)} archives > the intake's {MAX_FILES} entries per bundle; split "
                    "the bundle by symbol"))
        pairs = {}
    for (sym, day_s), fp in sorted(pairs.items()):
        a, c = fp.get("archive"), fp.get("checksum")
        if a is None:
            P.append(_p("MISSING_ARCHIVE", "a checksum file without its archive", c))
            continue
        if c is None:
            P.append(_p("MISSING_CHECKSUM", "an archive without its published .CHECKSUM file", a))
            continue
        try:
            day = date.fromisoformat(day_s)
        except ValueError:
            P.append(_p("BAD_DATE", f"{day_s!r} is not a calendar date", a))
            continue
        r = role_of(day)
        if r == CONSUMED:
            P.append(_p("ROLE_CONSUMED", f"{day_s} is in the consumed window (2025-01-01 to 2026-12-31)", a))
            continue
        if role in IMPORTABLE_ROLES and r != role:
            P.append(_p("ROLE_LEAKAGE", f"{day_s} belongs to {r}, not to this bundle's {role}", a))
            continue
        data = {}
        for rel, limit in ((a, MAX_ARCHIVE_BYTES), (c, MAX_CHECKSUM_BYTES)):   # each file reports its own path
            try:
                data[rel] = _read_regular(os.path.join(bundle, *rel.split("/")), limit)
            except _UnsafeFile as e:
                P.append(_p("UNSAFE_PATH", f"cannot read: {e}", rel))
            except _TooLarge as e:
                P.append(_p("FILE_TOO_LARGE", f"cannot read: {e}", rel))
            except (OSError, ValueError) as e:
                P.append(_p("UNREADABLE", f"cannot read ({e.__class__.__name__}: {e})", rel))
        if len(data) < 2:
            continue
        zdata, cdata = data[a], data[c]
        zsha = hashlib.sha256(zdata).hexdigest()
        cp = _check_checksum(cdata, a.split("/")[-1], zsha, c) + _check_zip(zdata, f"{sym}-1d-{day_s}.csv", a)
        if cp:
            P += cp
            continue
        if zsha in seen_sha:
            P.append(_p("DUPLICATE_CONTENT", f"the same archive bytes are also used for {seen_sha[zsha]}", a))
            continue
        seen_sha[zsha] = a
        nbytes += len(zdata) + len(cdata)
        by_sym.setdefault(sym, []).append(day)
        entries.append({"archive": a, "checksum": c, "date": day_s, "sha256": zsha, "symbol": sym})
    t_hash = time.perf_counter()
    symbols = {}
    for sym, days in sorted(by_sym.items()):
        days.sort()
        missing = [(days[i] + timedelta(days=1)).isoformat() for i in range(len(days) - 1)
                   if days[i + 1] != days[i] + timedelta(days=1)]
        if missing:
            P.append(_p("GAP", f"{sym}: bars missing after {', '.join(missing[:5])}; the intake never fills gaps",
                        sym))
        symbols[sym] = {"first_date": days[0].isoformat(), "last_date": days[-1].isoformat(), "days": len(days)}
    if retrieved is not None and by_sym:
        last_close = datetime.combine(max(max(v) for v in by_sym.values()) + timedelta(days=1), datetime.min.time(),
                                      tzinfo=timezone.utc)
        if retrieved < last_close:
            P.append(_p("PROVENANCE", f"retrieved_at is before the last bar closed ({last_close.isoformat()})"))
    manifest = {"schema": MANIFEST_SCHEMA, "source": SOURCE_ID, "market": "spot", "quote": "USDT", "interval": "1d",
                "requested_role": role, "retrieved_at": retrieved_at, "retrieved_by": retrieved_by,
                "retrieval_method": "manual_download", "archive_base_url": archive_base_url,
                "operator_statement": OPERATOR_STATEMENT, "files": entries}
    data = manifest_bytes(manifest)
    if len(data) > MAX_MANIFEST_BYTES:
        P.append(_p("TOO_MANY_FILES", f"the manifest would exceed {MAX_MANIFEST_BYTES} bytes; split the bundle"))
    return {"problems": _sorted(P), "manifest": manifest, "bytes": data, "has_manifest": has_manifest,
            "has_partial": has_partial,
            "counts": {"archives": len(entries), "files": 2 * len(entries), "symbols": len(symbols),
                       "input_bytes": nbytes, "manifest_bytes": len(data)},
            "symbols": symbols,
            "timing_seconds": {"scan": round(t_scan - t0, 3), "hash_and_check": round(t_hash - t_scan, 3)}}


# ===================================================================================== writing
def _write_once(bundle: str, data: bytes) -> None:
    final, partial = os.path.join(bundle, MANIFEST_NAME), os.path.join(bundle, PARTIAL_NAME)
    fd = os.open(partial, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o644)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(partial, final)          # exclusive: fails if a manifest appeared meanwhile
    finally:
        if os.path.lexists(partial):
            os.unlink(partial)


def _out(command: str, bundle: str, now: datetime, **kw) -> Dict[str, Any]:
    out = {"command": command, "tool": TOOL, "bundle": bundle, "now": now.isoformat(), "real_access": False,
           "monthly_archives": "PENDING (D-P1)", **kw}
    out["readiness"] = {"manifest_present": out.get("status") in ("BUILT", "ALREADY_BUILT", "VERIFIED"),
                        "ready_for_intake_preflight": out.get("status") in ("BUILT", "ALREADY_BUILT", "VERIFIED"),
                        "next": "run the intake's preflight on this bundle, then import" if out.get("status") in
                        ("BUILT", "ALREADY_BUILT", "VERIFIED") else "fix the listed problems and run build again"}
    return out


def build(bundle: str, role: str, retrieved_by: str, retrieved_at: str, archive_base_url: str = DEFAULT_BASE_URL,
          dry_run: bool = False, now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    t0 = time.perf_counter()
    bundle = os.path.abspath(bundle)
    bad = _refuse_bundle(bundle)
    if bad:
        return _out("build", bundle, now, status="REFUSED", exit_code=EXIT_REFUSED, problems=[bad])
    removed_partial = False
    partial = os.path.join(bundle, PARTIAL_NAME)
    # Only a regular file can be this tool's own leftover from an interrupted write; a link or folder is left for _scan.
    if not dry_run and os.path.lexists(partial) and not _is_link(partial) and stat.S_ISREG(os.lstat(partial).st_mode):
        os.unlink(partial)
        removed_partial = True
    ev = evaluate(bundle, role, retrieved_by, retrieved_at, archive_base_url, now)
    base = {"counts": ev["counts"], "symbols": ev["symbols"], "removed_stale_partial": removed_partial}
    timing = dict(ev["timing_seconds"])
    if ev["problems"]:
        timing["total"] = round(time.perf_counter() - t0, 3)
        return _out("build", bundle, now, status="REJECTED", exit_code=EXIT_REJECTED, problems=ev["problems"],
                    timing_seconds=timing, **base)
    sha = hashlib.sha256(ev["bytes"]).hexdigest()
    final = os.path.join(bundle, MANIFEST_NAME)
    status = "DRY_RUN_OK" if dry_run else "BUILT"
    if ev["has_manifest"]:
        try:
            existing = _read_regular(final, MAX_MANIFEST_BYTES)
        except (OSError, ValueError) as e:
            existing = None
            problems = [_p("MANIFEST_EXISTS", f"an existing manifest cannot be read ({e}); it is never replaced",
                           MANIFEST_NAME)]
        if existing == ev["bytes"]:
            status = "ALREADY_BUILT"
        else:
            if existing is not None:
                problems = [_p("MANIFEST_EXISTS", "a different manifest already exists; it is never overwritten "
                               "(remove it by hand only if it was never imported)", MANIFEST_NAME)]
            timing["total"] = round(time.perf_counter() - t0, 3)
            return _out("build", bundle, now, status="REJECTED", exit_code=EXIT_REJECTED, problems=problems,
                        manifest_sha256_would_be=sha, timing_seconds=timing, **base)
    elif not dry_run:
        tw = time.perf_counter()
        try:
            _write_once(bundle, ev["bytes"])
        except FileExistsError:
            return _out("build", bundle, now, status="REJECTED", exit_code=EXIT_REJECTED,
                        problems=[_p("MANIFEST_EXISTS", "a manifest appeared while building; nothing was written",
                                     MANIFEST_NAME)], timing_seconds=timing, **base)
        timing["write"] = round(time.perf_counter() - tw, 3)
    timing["total"] = round(time.perf_counter() - t0, 3)
    return _out("build", bundle, now, status=status, exit_code=EXIT_OK, problems=[], manifest_sha256=sha,
                timing_seconds=timing, **base)


def verify(bundle: str, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Read-only: does the existing manifest equal the one these files would give today?"""
    now = now or datetime.now(timezone.utc)
    t0 = time.perf_counter()
    bundle = os.path.abspath(bundle)
    bad = _refuse_bundle(bundle)
    if bad:
        return _out("verify", bundle, now, status="REFUSED", exit_code=EXIT_REFUSED, problems=[bad])
    try:
        raw = _read_regular(os.path.join(bundle, MANIFEST_NAME), MAX_MANIFEST_BYTES)
        m = json.loads(raw.decode("utf-8"))
        args = (m["requested_role"], m["retrieved_by"], m["retrieved_at"], m["archive_base_url"])
    except (OSError, ValueError, KeyError, TypeError, UnicodeDecodeError) as e:
        return _out("verify", bundle, now, status="MISMATCH", exit_code=EXIT_REJECTED,
                    problems=[_p("MANIFEST_UNREADABLE", f"{e.__class__.__name__}: {e}", MANIFEST_NAME)])
    ev = evaluate(bundle, *args, now=now)
    timing = {**ev["timing_seconds"], "total": round(time.perf_counter() - t0, 3)}
    problems = list(ev["problems"])
    if ev["has_partial"]:
        problems.append(_p("UNEXPECTED_FILE", "an interrupted build left a partial manifest", PARTIAL_NAME))
    if not problems and ev["bytes"] != raw:
        problems.append(_p("MISMATCH", "the manifest differs from the one these files give", MANIFEST_NAME))
    ok = not problems
    return _out("verify", bundle, now, status="VERIFIED" if ok else "MISMATCH",
                exit_code=EXIT_OK if ok else EXIT_REJECTED, problems=_sorted(problems),
                manifest_sha256=hashlib.sha256(raw).hexdigest(), counts=ev["counts"], timing_seconds=timing)


# ===================================================================================== command line
class _Parser(argparse.ArgumentParser):
    def error(self, message):
        print(json.dumps({"status": "REFUSED", "exit_code": EXIT_REFUSED, "problems": [_p("USAGE", message)]},
                         indent=1, sort_keys=True))
        sys.exit(EXIT_REFUSED)


def main(argv: Optional[List[str]] = None) -> int:
    ap = _Parser(prog="python -m core.bundle_manifest", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build", help="check a bundle folder and write its manifest once")
    b.add_argument("--bundle", required=True)
    b.add_argument("--role", required=True, choices=list(IMPORTABLE_ROLES) + [CONSUMED])
    b.add_argument("--retrieved-by", required=True)
    b.add_argument("--retrieved-at", required=True, help="ISO time with a time zone, after the last download")
    b.add_argument("--archive-base-url", default=DEFAULT_BASE_URL, help="provenance only; never fetched")
    b.add_argument("--dry-run", action="store_true", help="check and report; write nothing")
    v = sub.add_parser("verify", help="read-only: compare the manifest with the files")
    v.add_argument("--bundle", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        out = build(a.bundle, a.role, a.retrieved_by, a.retrieved_at, a.archive_base_url, a.dry_run)
    elif a.cmd == "verify":
        out = verify(a.bundle)
    else:
        ap.error("a command is required: build or verify")
        return EXIT_REFUSED
    print(json.dumps(out, indent=1, sort_keys=True))
    return out["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
