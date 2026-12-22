"""P2: offline bundle-manifest builder. Fixture archives only; nothing is fetched (run under the network guard)."""
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import textwrap
import zipfile
import zlib
from datetime import date, datetime, timedelta, timezone

import pytest

from core import bundle_manifest as BM
from core import market_intake as MI

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOW = datetime(2026, 11, 8, tzinfo=timezone.utc)
RET_AT = "2026-11-01T00:00:00+00:00"
DAY = 86_400_000


def bar_line(sym, day, unit=1):
    t = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp()) * 1000
    seed = int(hashlib.sha256(f"{sym}{day}".encode()).hexdigest()[:6], 16) % 50
    c = 100 + seed
    return (f"{t * unit},{c}.0,{c + 1}.5,{c - 1}.5,{c}.25,1000.0,{(t + DAY) * unit - 1},{c * 1000}.0,42,500.0,"
            f"{c * 500}.0,0")


def zip_bytes(member, text):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(zipfile.ZipInfo(member, date_time=(2024, 1, 1, 0, 0, 0)), text)
    return buf.getvalue()


def put_day(bundle, sym, day, data=None, checksum=None, name=None):
    d = os.path.join(bundle, sym)
    os.makedirs(d, exist_ok=True)
    name = name or f"{sym}-1d-{day.isoformat()}.zip"
    data = data if data is not None else zip_bytes(f"{sym}-1d-{day.isoformat()}.csv", bar_line(sym, day) + "\n")
    with open(os.path.join(d, name), "wb") as f:
        f.write(data)
    ck = checksum if checksum is not None else f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode()
    with open(os.path.join(d, name + ".CHECKSUM"), "wb") as f:
        f.write(ck)
    return os.path.join(d, name)


def make(tmp, syms=("ZZAUSDT", "ZZBUSDT"), first=date(2024, 3, 1), days=5, name="bundle"):
    b = str(tmp / name)
    os.makedirs(b, exist_ok=True)
    for s in syms:
        for i in range(days):
            put_day(b, s, first + timedelta(days=i))
    return b


def build(b, **kw):
    args = {"role": "EXPLORATION", "retrieved_by": "fixture operator", "retrieved_at": RET_AT, "now": NOW}
    args.update(kw)
    return BM.build(b, args.pop("role"), args.pop("retrieved_by"), args.pop("retrieved_at"), now=args.pop("now"),
                    **args)


def codes(out):
    return sorted({p["code"] for p in out["problems"]})


def tree(path):
    out = {}
    for d, _, fs in os.walk(path):
        for f in fs:
            p = os.path.join(d, f)
            out[os.path.relpath(p, path)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


# ------------------------------------------------------------------------------------- contract
def test_contract_constants_equal_the_intakes():
    for k in ("MANIFEST_SCHEMA", "MANIFEST_NAME", "SOURCE_ID", "OPERATOR_STATEMENT", "MAX_MANIFEST_BYTES",
              "MAX_ARCHIVE_BYTES", "MAX_MEMBER_BYTES", "MAX_CHECKSUM_BYTES", "MAX_FILES", "EXPLORATION_LAST",
              "CONSUMED_FIRST", "FRESH_FIRST", "WARMUP_LAST", "HOLDOUT_FIRST", "FRESH_FROM_DT", "HOLDOUT_FROM_DT",
              "IMPORTABLE_ROLES", "EXPLORATION", "CONSUMED", "WARMUP", "HOLDOUT"):
        assert getattr(BM, k) == getattr(MI, k), k
    for k in ("SYMBOL_RE", "ARCHIVE_PATH_RE", "CHECKSUM_RE"):
        assert getattr(BM, k).pattern == getattr(MI, k).pattern, k
    d = date(2024, 12, 25)
    while d < date(2027, 5, 10):
        assert BM.role_of(d) == MI.role_of(d)
        d += timedelta(days=3)
    assert MI.POLICY["source"]["id"] == BM.SOURCE_ID and MI.POLICY["source"]["file_granularity"] == "daily"


def test_the_url_rule_matches_the_intakes(tmp_path):
    b = make(tmp_path)
    m = json.loads(BM.evaluate(b, "EXPLORATION", "fixture operator", RET_AT, BM.DEFAULT_BASE_URL, NOW)["bytes"])
    for url, ok in ((BM.ARCHIVE_URL_PREFIX, True), (BM.DEFAULT_BASE_URL, True), ("https://example.com/", False),
                    ("http://data.binance.vision/", False)):
        problems = MI._check_manifest({**m, "archive_base_url": url}, NOW)[0]
        assert (problems == []) is ok, url
        assert (BM.evaluate(b, "EXPLORATION", "fixture operator", RET_AT, url, NOW)["problems"] == []) is ok, url


def test_composed_manifest_passes_the_intakes_manifest_check(tmp_path):
    b = make(tmp_path)
    out = build(b, dry_run=True)
    assert out["status"] == "DRY_RUN_OK"
    m = json.loads(BM.evaluate(b, "EXPLORATION", "fixture operator", RET_AT, BM.DEFAULT_BASE_URL, NOW)["bytes"])
    problems, retrieved, fatal = MI._check_manifest(m, NOW)
    assert problems == [] and not fatal and retrieved is not None


# ------------------------------------------------------------------------------------- success and the intake
def test_build_then_intake_preflight_and_import_accept(tmp_path):
    b = make(tmp_path)
    out = build(b)
    assert out["status"] == "BUILT" and out["exit_code"] == 0, out["problems"]
    assert out["counts"] == {"archives": 10, "files": 20, "symbols": 2, "input_bytes": out["counts"]["input_bytes"],
                             "manifest_bytes": out["counts"]["manifest_bytes"]}
    assert out["readiness"]["ready_for_intake_preflight"] and out["real_access"] is False
    data = open(os.path.join(b, BM.MANIFEST_NAME), "rb").read()
    assert hashlib.sha256(data).hexdigest() == out["manifest_sha256"]
    assert not os.path.exists(os.path.join(b, BM.PARTIAL_NAME))
    st = str(tmp_path / "state")
    pf = MI.preflight(b, st, now=NOW)
    assert pf["status"] == "PREFLIGHT_OK", pf["problems"]
    assert pf["bundle_sha256"] == out["manifest_sha256"]
    imp = MI.import_bundle(b, st, now=NOW)
    assert imp["status"] == "ACCEPTED" and imp["files"] == 10
    assert MI.status(st, now=NOW, full=True)["exit_code"] == 0


def test_microsecond_archives_are_accepted_by_both(tmp_path):
    b = str(tmp_path / "us")
    for i in range(3):
        day = date(2024, 6, 1) + timedelta(days=i)
        put_day(b, "ZZUSDT", day, data=zip_bytes(f"ZZUSDT-1d-{day}.csv", bar_line("ZZUSDT", day, unit=1000)))
    assert build(b)["status"] == "BUILT"
    assert MI.preflight(b, str(tmp_path / "s"), now=NOW)["status"] == "PREFLIGHT_OK"


def test_repeat_is_idempotent_and_deterministic(tmp_path):
    b = make(tmp_path)
    first = build(b)
    before = tree(b)
    mtime = os.stat(os.path.join(b, BM.MANIFEST_NAME)).st_mtime_ns
    again = build(b)
    assert again["status"] == "ALREADY_BUILT" and again["exit_code"] == 0
    assert again["manifest_sha256"] == first["manifest_sha256"]
    assert tree(b) == before and os.stat(os.path.join(b, BM.MANIFEST_NAME)).st_mtime_ns == mtime
    c = str(tmp_path / "copy")
    shutil.copytree(b, c)
    os.unlink(os.path.join(c, BM.MANIFEST_NAME))
    assert build(c)["manifest_sha256"] == first["manifest_sha256"]   # same files, same bytes, anywhere


def test_a_different_manifest_is_never_overwritten(tmp_path):
    b = make(tmp_path)
    build(b)
    before = tree(b)
    out = build(b, retrieved_by="someone else")
    assert out["status"] == "REJECTED" and codes(out) == ["MANIFEST_EXISTS"]
    put_day(b, "ZZAUSDT", date(2024, 3, 6))             # new files after the manifest was written
    out = build(b)
    assert codes(out) == ["MANIFEST_EXISTS"]
    assert {k: v for k, v in tree(b).items() if k in before} == before


def test_dry_run_and_verify_write_nothing(tmp_path):
    b = make(tmp_path)
    before = tree(b)
    assert build(b, dry_run=True)["status"] == "DRY_RUN_OK" and tree(b) == before
    build(b)
    before = tree(b)
    v = BM.verify(b, now=NOW)
    assert v["status"] == "VERIFIED" and v["exit_code"] == 0 and tree(b) == before


def test_verify_detects_changed_files(tmp_path):
    b = make(tmp_path)
    build(b)
    path = os.path.join(b, "ZZAUSDT", "ZZAUSDT-1d-2024-03-02.zip")
    data = zip_bytes("ZZAUSDT-1d-2024-03-02.csv", bar_line("ZZAUSDT", date(2024, 3, 2)).replace(",42,", ",43,"))
    put_day(b, "ZZAUSDT", date(2024, 3, 2), data=data)   # re-downloaded: new archive and matching checksum
    v = BM.verify(b, now=NOW)
    assert v["status"] == "MISMATCH" and codes(v) == ["MISMATCH"]
    with open(path, "ab") as f:
        f.write(b"x")
    assert "CHECKSUM_MISMATCH" in codes(BM.verify(b, now=NOW))
    os.unlink(os.path.join(b, BM.MANIFEST_NAME))
    with open(os.path.join(b, BM.MANIFEST_NAME), "wb") as f:
        f.write(b"{not json")
    assert codes(BM.verify(b, now=NOW)) == ["MANIFEST_UNREADABLE"]


def test_interrupted_write_leftover_is_cleaned_on_retry(tmp_path):
    b = make(tmp_path)
    with open(os.path.join(b, BM.PARTIAL_NAME), "wb") as f:
        f.write(b'{"half": ')
    out = build(b)
    assert out["status"] == "BUILT" and out["removed_stale_partial"] is True
    assert not os.path.exists(os.path.join(b, BM.PARTIAL_NAME))
    assert MI.preflight(b, str(tmp_path / "s"), now=NOW)["status"] == "PREFLIGHT_OK"


# ------------------------------------------------------------------------------------- rejections (write nothing)
def _bad_member(b):
    put_day(b, "ZZAUSDT", date(2024, 3, 2), data=zip_bytes("other.csv", "x"))


def _two_members(b):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("ZZAUSDT-1d-2024-03-02.csv", "a")
        zf.writestr("extra.csv", "b")
    put_day(b, "ZZAUSDT", date(2024, 3, 2), data=buf.getvalue())


CASES = {
    "checksum_mismatch": (lambda b: put_day(b, "ZZAUSDT", date(2024, 3, 2), checksum=b"0" * 64 + b"  ZZAUSDT-1d-2024-03-02.zip\n"),
                          "CHECKSUM_MISMATCH"),
    "checksum_names_other_file": (lambda b: put_day(b, "ZZAUSDT", date(2024, 3, 2), checksum=(
        hashlib.sha256(open(os.path.join(b, "ZZAUSDT", "ZZAUSDT-1d-2024-03-02.zip"), "rb").read()).hexdigest()
        + "  other.zip\n").encode()), "CHECKSUM_FILE_MALFORMED"),
    "checksum_garbage": (lambda b: put_day(b, "ZZAUSDT", date(2024, 3, 2), checksum=b"not a checksum"),
                         "CHECKSUM_FILE_MALFORMED"),
    "missing_checksum": (lambda b: os.unlink(os.path.join(b, "ZZAUSDT", "ZZAUSDT-1d-2024-03-02.zip.CHECKSUM")),
                         "MISSING_CHECKSUM"),
    "orphan_checksum": (lambda b: os.unlink(os.path.join(b, "ZZAUSDT", "ZZAUSDT-1d-2024-03-02.zip")),
                        "MISSING_ARCHIVE"),
    "not_a_zip": (lambda b: put_day(b, "ZZAUSDT", date(2024, 3, 2), data=b"PK not really"), "ARCHIVE_MALFORMED"),
    "wrong_member": (_bad_member, "ARCHIVE_MALFORMED"),
    "two_members": (_two_members, "ARCHIVE_MALFORMED"),
    "too_large": (lambda b: put_day(b, "ZZAUSDT", date(2024, 3, 2), data=b"0" * (BM.MAX_ARCHIVE_BYTES + 1)),
                  "FILE_TOO_LARGE"),
    "copied_from_another_day": (lambda b: put_day(b, "ZZAUSDT", date(2024, 3, 2), data=open(
        os.path.join(b, "ZZAUSDT", "ZZAUSDT-1d-2024-03-03.zip"), "rb").read()), "ARCHIVE_MALFORMED"),
    "gap": (lambda b: [os.unlink(os.path.join(b, "ZZAUSDT", f"ZZAUSDT-1d-2024-03-03.zip{x}")) for x in ("", ".CHECKSUM")],
            "GAP"),
    "unexpected_top_file": (lambda b: open(os.path.join(b, "notes.txt"), "w").write("x"), "UNEXPECTED_FILE"),
    "unexpected_symbol_file": (lambda b: open(os.path.join(b, "ZZAUSDT", "readme.txt"), "w").write("x"),
                               "UNEXPECTED_FILE"),
    "nested_folder": (lambda b: os.makedirs(os.path.join(b, "ZZAUSDT", "sub")), "UNEXPECTED_FILE"),
    "lowercase_symbol_folder": (lambda b: put_day(b, "zzcusdt", date(2024, 3, 1)), "UNEXPECTED_FILE"),
    "non_usdt_folder": (lambda b: put_day(b, "ZZBTC", date(2024, 3, 1)), "UNEXPECTED_FILE"),
    "symbol_mismatch": (lambda b: put_day(b, "ZZAUSDT", date(2024, 3, 9), name="ZZBUSDT-1d-2024-03-09.zip"),
                        "UNEXPECTED_FILE"),
    "lowercase_extension": (lambda b: put_day(b, "ZZAUSDT", date(2024, 3, 6), name="ZZAUSDT-1d-2024-03-06.ZIP"),
                            "UNEXPECTED_FILE"),
    "monthly_archive": (lambda b: put_day(b, "ZZAUSDT", date(2024, 3, 1), name="ZZAUSDT-1d-2024-03.zip"),
                        "MONTHLY_PENDING"),
    "bad_date": (lambda b: put_day(b, "ZZAUSDT", date(2024, 3, 1), name="ZZAUSDT-1d-2024-02-30.zip"), "BAD_DATE"),
    "consumed_date": (lambda b: put_day(b, "ZZAUSDT", date(2025, 6, 1)), "ROLE_CONSUMED"),
    "role_leakage": (lambda b: put_day(b, "ZZAUSDT", date(2027, 1, 2)), "ROLE_LEAKAGE"),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_invalid_inputs_are_rejected_and_nothing_is_written(tmp_path, case):
    b = make(tmp_path)
    mutate, code = CASES[case]
    mutate(b)
    before = tree(b)
    out = build(b)
    assert out["status"] == "REJECTED" and out["exit_code"] == 2, out
    assert code in codes(out), (case, codes(out))
    assert tree(b) == before and not os.path.exists(os.path.join(b, BM.MANIFEST_NAME))
    assert out["readiness"]["ready_for_intake_preflight"] is False


MEMBER = "ZZAUSDT-1d-2024-03-02.csv"
REL = "ZZAUSDT/ZZAUSDT-1d-2024-03-02.zip"


def _zip(payload, method=zipfile.ZIP_DEFLATED):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as zf:
        zf.writestr(MEMBER, payload)
    return buf.getvalue()


def _patch_header(data, crc=None, compressed=None, size=None):
    """Rewrite fields of the only member's central-directory header (what zipfile trusts)."""
    out, at = bytearray(data), data.rindex(b"PK\x01\x02")
    for offset, value in ((16, crc), (20, compressed), (24, size)):
        if value is not None:
            struct.pack_into("<I", out, at + offset, value)
    return bytes(out)


def _broken_stream():
    out = bytearray(_zip(b"1,2,3\n" * 50))
    out[30 + len(MEMBER)] = 0xFF        # the first deflate byte: a reserved block type, so zlib.error
    return bytes(out)


def _past_the_end():
    data = _zip(b"1,2,3\n", zipfile.ZIP_STORED)
    return _patch_header(data, compressed=len(data) * 2)


BIG = b"7" * (BM.MAX_MEMBER_BYTES + 1)
BAD_MEMBERS = {
    "wrong_crc": (lambda: _patch_header(_zip(b"1,2,3\n"), crc=1), "CRC"),
    "changed_stored_byte": (lambda: _zip(b"1,2,3\n", zipfile.ZIP_STORED).replace(b"1,2,3", b"1,2,4"), "CRC"),
    "broken_stream": (_broken_stream, "cannot be read (error"),
    "truncated_stream": (lambda: _patch_header(_zip(bytes(range(256))), compressed=20), "cannot be read"),
    "data_past_the_end": (_past_the_end, "cannot be read (EOFError"),
    "understated_size": (lambda: _patch_header(_zip(BIG), size=10), "decompresses to more than"),
    "understated_size_forged_crc": (lambda: _patch_header(_zip(BIG), size=10, crc=zlib.crc32(BIG[:10])),
                                    "CRC"),
    "small_but_understated_forged_crc": (lambda: _patch_header(_zip(b"1,2,3\n"), size=3, crc=zlib.crc32(b"1,2")),
                                         "CRC"),
    "small_but_understated": (lambda: _patch_header(_zip(b"1,2,3\n"), size=3), "holds 6 bytes"),
    "overstated_size": (lambda: _patch_header(_zip(b"1,2,3\n"), size=60), "holds 6 bytes"),
}


@pytest.mark.parametrize("case", sorted(BAD_MEMBERS))
def test_member_data_that_does_not_match_its_header_is_rejected(tmp_path, case):
    craft, words = BAD_MEMBERS[case]
    data = craft()
    problems = BM._check_zip(data, MEMBER, REL)
    assert [p["code"] for p in problems] == ["ARCHIVE_MALFORMED"]
    assert words in problems[0]["detail"] and problems[0]["file"] == REL
    b = make(tmp_path)
    put_day(b, "ZZAUSDT", date(2024, 3, 2), data=data)      # its published checksum matches these bytes
    out = build(b)
    assert out["status"] == "REJECTED" and out["exit_code"] == 2 and problems[0] in out["problems"]
    assert not os.path.exists(os.path.join(b, BM.MANIFEST_NAME))


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_a_member_of_exactly_the_size_limit_passes(method):
    assert BM._check_zip(_zip(BIG[:-1], method), MEMBER, REL) == []
    assert [p["code"] for p in BM._check_zip(_zip(BIG, method), MEMBER, REL)] == ["ARCHIVE_MALFORMED"]


def test_duplicate_archive_bytes_are_rejected_even_past_the_member_check(tmp_path, monkeypatch):
    # a copied archive already fails the member-name check (the member names its symbol and date); the duplicate-
    # content check is a second, independent guard
    b = make(tmp_path)
    put_day(b, "ZZAUSDT", date(2024, 3, 2), data=open(os.path.join(b, "ZZAUSDT", "ZZAUSDT-1d-2024-03-03.zip"),
                                                      "rb").read())
    monkeypatch.setattr(BM, "_check_zip", lambda data, member, rel: [])
    out = build(b)
    assert out["status"] == "REJECTED" and "DUPLICATE_CONTENT" in codes(out)   # the dropped day also leaves a GAP
    assert not os.path.exists(os.path.join(b, BM.MANIFEST_NAME))


@pytest.mark.parametrize("kw,code", [
    ({"retrieved_at": "2026-11-01T00:00:00"}, "PROVENANCE"),               # no time zone
    ({"retrieved_at": "2026-11-01T00:00:00Z"}, "PROVENANCE"),              # the intake's parser refuses "Z"
    ({"retrieved_at": "2026-12-01T00:00:00+00:00"}, "PROVENANCE"),         # future
    ({"retrieved_at": "2024-03-05T12:00:00+00:00"}, "PROVENANCE"),         # before the last bar closed
    ({"retrieved_by": "  "}, "PROVENANCE"),
    ({"archive_base_url": "https://example.com/"}, "PROVENANCE"),
    ({"role": "CONSUMED"}, "ROLE_CONSUMED"),
    ({"role": "WARMUP"}, "NOT_YET_ELIGIBLE"),
    ({"role": "HOLDOUT"}, "NOT_YET_ELIGIBLE"),
])
def test_bad_provenance_or_role_is_rejected(tmp_path, kw, code):
    b = make(tmp_path)
    out = build(b, **kw)
    assert out["status"] == "REJECTED" and code in codes(out)
    assert not os.path.exists(os.path.join(b, BM.MANIFEST_NAME))


def test_fresh_roles_follow_their_windows_once_eligible(tmp_path):
    later = datetime(2027, 6, 1, tzinfo=timezone.utc)
    b = make(tmp_path, first=date(2027, 1, 1), days=3)
    assert build(b, role="WARMUP", retrieved_at="2027-05-02T00:00:00+00:00", now=later, dry_run=True)["status"] \
        == "DRY_RUN_OK"
    assert "ROLE_LEAKAGE" in codes(build(b, role="HOLDOUT", retrieved_at="2027-05-02T00:00:00+00:00", now=later))


def test_empty_and_oversized_bundles(tmp_path, monkeypatch):
    e = str(tmp_path / "empty")
    os.makedirs(e)
    assert codes(build(e)) == ["EMPTY_BUNDLE"]
    b = make(tmp_path)
    monkeypatch.setattr(BM, "MAX_FILES", 9)
    assert "TOO_MANY_FILES" in codes(build(b))


def test_unsafe_bundle_folders_are_refused(tmp_path, monkeypatch):
    assert build(str(tmp_path / "missing"))["status"] == "REFUSED"
    b = make(tmp_path)
    monkeypatch.setattr(BM, "APP_ROOT", str(tmp_path))     # a bundle inside the application folder
    out = build(b)
    assert out["status"] == "REFUSED" and out["exit_code"] == 15 and codes(out) == ["UNSAFE_PATH"]
    assert not os.path.exists(os.path.join(b, BM.MANIFEST_NAME))


def test_links_are_refused(tmp_path):
    b = make(tmp_path)
    target = os.path.join(b, "ZZAUSDT", "ZZAUSDT-1d-2024-03-02.zip")
    try:
        os.symlink(target, os.path.join(b, "ZZAUSDT", "ZZAUSDT-1d-2024-03-06.zip"))
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available to this account")
    assert "UNSAFE_PATH" in codes(build(b))


# ------------------------------------------------------------------------------------- command line and isolation
def _cli(args):
    return subprocess.run([sys.executable, "-m", "core.bundle_manifest", *args], cwd=APP, capture_output=True,
                          text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})


def test_command_line_exit_codes(tmp_path):
    b = make(tmp_path)
    p = _cli(["build", "--bundle", b, "--role", "EXPLORATION", "--retrieved-by", "fixture operator",
              "--retrieved-at", RET_AT])
    out = json.loads(p.stdout)
    assert p.returncode == 0 and out["status"] == "BUILT" and "timing_seconds" in out
    p = _cli(["build", "--bundle", b, "--role", "EXPLORATION", "--retrieved-by", "fixture operator",
              "--retrieved-at", RET_AT])
    assert p.returncode == 0 and json.loads(p.stdout)["status"] == "ALREADY_BUILT"
    p = _cli(["verify", "--bundle", b])
    assert p.returncode == 0 and json.loads(p.stdout)["status"] == "VERIFIED"
    p = _cli(["build", "--bundle", b])
    assert p.returncode == 15 and json.loads(p.stdout)["status"] == "REFUSED"
    p = _cli([])
    assert p.returncode == 15


def test_the_tool_loads_no_application_or_network_code():
    code = textwrap.dedent("""
        import json, sys
        before = set(sys.modules)
        import core.bundle_manifest
        print(json.dumps(sorted(set(sys.modules) - before)))
    """)
    p = subprocess.run([sys.executable, "-c", code], cwd=APP, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    loaded = json.loads(p.stdout)
    assert [m for m in loaded if m.startswith("core")] == ["core", "core.bundle_manifest"] or \
        [m for m in loaded if m.startswith("core")] == ["core.bundle_manifest"]
    assert not [m for m in loaded if m.split(".")[0] in ("socket", "ssl", "http", "urllib", "urllib3", "requests",
                                                         "ccxt", "websockets", "streamlit", "asyncio")]
    src = open(os.path.join(APP, "core", "bundle_manifest.py"), encoding="utf-8").read()
    assert "import socket" not in src and "urllib" not in src and "requests" not in src


def test_nothing_outside_the_tests_imports_the_tool():
    hits = []
    for d, dirs, files in os.walk(APP):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            path = os.path.join(d, fn)
            if fn.endswith(".py") and path != os.path.join(APP, "core", "bundle_manifest.py"):
                if "bundle_manifest" in open(path, encoding="utf-8", errors="replace").read():
                    hits.append(os.path.relpath(path, APP))
    assert hits == []


def test_live_trading_is_still_locked():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
