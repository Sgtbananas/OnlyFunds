"""Offline market-data intake (paper-test setup): fixture archives and isolated state only.

Every archive here is generated in a temporary folder at test time, with fixture symbols (``ZZA…USDT``) and
made-up prices. Nothing is fetched, no real archive is read, and no real holdout exists or is tested. Fresh-data
(WARMUP / HOLDOUT) tests pass a simulated ``now`` to the Python API; the command line always uses the real clock.
"""
import ast
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import date, datetime, timedelta, timezone

import pytest

from core import market_intake as MI
from core.research_engine import datasets as RD

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTC = timezone.utc
NOW = datetime(2026, 11, 8, 12, tzinfo=UTC)          # today: only EXPLORATION can be accepted
EXP_DAYS = [date(2024, 12, 25) + timedelta(days=i) for i in range(7)]   # 2024-12-25 .. 2024-12-31
SYMS = ("ZZAUSDT", "ZZBUSDT")


# ======================================================================== fixture builders
def _price(sym, day):
    h = int(hashlib.sha256(f"{sym}{day}".encode()).hexdigest()[:8], 16)
    return 10 + (h % 9000) / 100.0


def kline_line(sym, day, unit="ms", **over):
    t = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * 1000
    f = 1000 if unit == "us" else 1
    o = _price(sym, day)
    c = round(o * 1.01, 2)
    fields = {"open_time": t * f, "open": f"{o:.2f}", "high": f"{c * 1.02:.2f}", "low": f"{o * 0.98:.2f}",
              "close": f"{c:.2f}", "volume": "1234.50000000", "close_time": (t + MI.DAY_MS) * f - 1,
              "quote_volume": "123450.00000000", "count": 321, "taker_buy_volume": "600.00000000",
              "taker_buy_quote_volume": "60000.00000000", "ignore": "0"}
    fields.update(over)
    return ",".join(str(fields[k]) for k in MI.ARCHIVE_HEADER.split(","))


def make_zip(member, payload: bytes, extra=None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(zipfile.ZipInfo(member, (2025, 1, 1, 0, 0, 0)), payload)
        for name, data in (extra or {}).items():
            z.writestr(zipfile.ZipInfo(name, (2025, 1, 1, 0, 0, 0)), data)
    return buf.getvalue()


def make_bundle(root, role, days_by_sym, retrieved_at=None, line=None, zip_override=None, checksum_override=None,
                manifest_over=None, entry_over=None):
    """Write a bundle folder: archives, published-style checksum files and the manifest."""
    os.makedirs(root, exist_ok=True)
    files = []
    for sym, days in days_by_sym.items():
        os.makedirs(os.path.join(root, sym), exist_ok=True)
        for d in days:
            name = f"{sym}-1d-{d.isoformat()}"
            text = (line(sym, d) if line else kline_line(sym, d)) + "\n"
            z = (zip_override(sym, d) if zip_override else None) or make_zip(name + ".csv", text.encode())
            zsha = hashlib.sha256(z).hexdigest()
            with open(os.path.join(root, sym, name + ".zip"), "wb") as f:
                f.write(z)
            cs = (checksum_override(sym, d, zsha) if checksum_override else None) or f"{zsha}  {name}.zip\n"
            with open(os.path.join(root, sym, name + ".zip.CHECKSUM"), "wb") as f:
                f.write(cs.encode() if isinstance(cs, str) else cs)
            e = {"symbol": sym, "date": d.isoformat(), "archive": f"{sym}/{name}.zip",
                 "checksum": f"{sym}/{name}.zip.CHECKSUM", "sha256": zsha}
            if entry_over:
                e = entry_over(e) or e
            files.append(e)
    m = {"schema": MI.MANIFEST_SCHEMA, "source": MI.SOURCE_ID, "market": "spot", "quote": "USDT", "interval": "1d",
         "requested_role": role, "retrieved_at": retrieved_at or "2026-11-01T00:00:00+00:00",
         "retrieved_by": "fixture operator", "retrieval_method": "manual_download",
         "archive_base_url": "https://data.binance.vision/data/spot/daily/klines/",
         "operator_statement": MI.OPERATOR_STATEMENT, "files": files}
    m.update(manifest_over or {})
    with open(os.path.join(root, MI.MANIFEST_NAME), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1)
    return root


def make_calibration(root, status="CALIBRATED", prepared="2026-12-01T00:00:00+00:00", over=None):
    os.makedirs(root, exist_ok=True)
    ev = {}
    for name, text in (("fee_schedule.txt", "FIXTURE: regular-tier fee schedule capture (test only)\n"),
                       ("spread_sample.csv", "FIXTURE,exploration,sample\n")):
        with open(os.path.join(root, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        ev[name] = hashlib.sha256(text.encode()).hexdigest()

    def comp(model, params, files, data=True):
        c = {"status": status, "model": model, "parameters": params, "unit": "fraction", "source": "FIXTURE",
             "as_of": "2026-11-30", "evidence": [{"path": p, "sha256": ev[p]} for p in files]}
        if data:
            c.update({"data_role": "EXPLORATION", "data_window": ["2024-01-01", "2024-12-31"]})
        return c
    rec = {"schema": MI.CALIBRATION_SCHEMA, "venue": "binance_spot", "quote": "USDT", "fee_basis": "regular_tier",
           "prepared_by": "fixture operator", "prepared_at": prepared,
           "components": {"fee": comp("taker_per_side", {"taker": 0.5}, ["fee_schedule.txt"], data=False),
                          "spread": comp("hlc_estimate", {"floor": 0.5}, ["spread_sample.csv"]),
                          "slippage": comp("sqrt_impact", {"y": 0.5}, ["spread_sample.csv"])}}
    if over:
        over(rec)
    with open(os.path.join(root, MI.CALIBRATION_NAME), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    return root


def tree(path):
    out = {}
    for d, _, fs in os.walk(str(path)):
        for fn in fs:
            p = os.path.join(d, fn)
            if fn == "intake.lock":
                continue
            out[os.path.relpath(p, str(path))] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def codes(out):
    return sorted({p["code"] for p in out["problems"]})


@pytest.fixture
def env(tmp_path):
    return {"state": str(tmp_path / "state"), "tmp": tmp_path}


def exp_bundle(env, name="b1", days=EXP_DAYS, syms=SYMS, **kw):
    return make_bundle(str(env["tmp"] / name), "EXPLORATION", {s: days for s in syms}, **kw)


# ======================================================================== the policy
def test_policy_matches_the_approved_setup_and_rl1():
    assert MI.EXPLORATION_LAST == date(2024, 12, 31) and RD.EXPLORATION_END == "2024-12-31"
    assert MI.CONSUMED_FIRST == date(2025, 1, 1) and RD.CONSUMED_FROM == "2025-01-01"
    assert MI.FRESH_FIRST == date(2027, 1, 1) and MI.WARMUP_LAST == date(2027, 4, 30)
    assert MI.HOLDOUT_FIRST == date(2027, 5, 1) and MI.WARMUP_BARS == 120
    assert MI.POLICY["fresh_data_eligible_from"] == "2027-01-01T00:00:00Z"
    assert MI.POLICY["holdout_from"] == "2027-05-01T00:00:00Z"
    assert MI.POLICY["cost_basis"]["fee_basis"] == "regular_tier"
    assert MI.POLICY["source"]["quote"] == "USDT" and MI.POLICY["source"]["file_granularity"] == "daily"
    # no fee, spread or slippage number is decided in code
    assert not re.search(r"\b0\.00[0-9]+\b", json.dumps(MI.POLICY))
    assert [MI.role_of(d) for d in (date(2024, 12, 31), date(2025, 1, 1), date(2026, 12, 31), date(2027, 1, 1),
                                    date(2027, 4, 30), date(2027, 5, 1))] == \
        ["EXPLORATION", "CONSUMED", "CONSUMED", "WARMUP", "WARMUP", "HOLDOUT"]
    assert RD.CONFIRMATORY_START is None and RD.ENABLED_ROLES == ("SYNTHETIC",)   # RL1 is not changed


# ======================================================================== acceptance and idempotency
def test_exploration_bundle_is_accepted_as_rl1_segments(env):
    b = exp_bundle(env)
    pre = MI.preflight(b, env["state"], now=NOW)
    assert pre["status"] == "PREFLIGHT_OK" and pre["exit_code"] == 0
    assert not os.path.exists(env["state"]), "preflight writes nothing"
    out = MI.import_bundle(b, env["state"], now=NOW)
    assert out["status"] == "ACCEPTED" and out["files"] == 14
    s = MI.IntakeState(env["state"]).read_series("EXPLORATION", "ZZAUSDT")
    rows = RD.csv_to_rows(s["csv"])
    assert s["csv"].decode().startswith(RD.CSV_HEADER + "\n") and len(rows) == 7
    assert rows[0]["created_at"] == 1735084800000 and rows[-1]["created_at"] == 1735603200000
    assert rows[0]["open"] == float(f"{_price('ZZAUSDT', EXP_DAYS[0]):.2f}")
    st = MI.status(env["state"], now=NOW)
    assert st["status"] == "OK" and st["roles"]["EXPLORATION"]["symbols"] == 2
    assert st["roles"]["EXPLORATION"]["series"]["ZZBUSDT"]["bars"] == 7
    assert set(st["roles"]) == {"EXPLORATION"}
    # every accepted archive is kept unedited, content-addressed
    for fe in json.load(open(os.path.join(b, MI.MANIFEST_NAME)))["files"]:
        assert open(os.path.join(env["state"], "raw", fe["sha256"]), "rb").read() == \
            open(os.path.join(b, *fe["archive"].split("/")), "rb").read()


def test_a_retried_import_is_idempotent_and_writes_nothing(env):
    b = exp_bundle(env)
    first = MI.import_bundle(b, env["state"], now=NOW)
    before = tree(env["state"])
    again = MI.import_bundle(b, env["state"], now=NOW + timedelta(hours=3))
    assert again["status"] == "ALREADY_ACCEPTED" and again["exit_code"] == 0
    assert again["segments"] == first["segments"]
    assert tree(env["state"]) == before
    assert MI.preflight(b, env["state"], now=NOW)["status"] == "ALREADY_ACCEPTED"


def test_the_same_inputs_give_byte_identical_state(env, tmp_path):
    b = exp_bundle(env)
    s1, s2 = str(tmp_path / "s1"), str(tmp_path / "s2")
    MI.import_bundle(b, s1, now=NOW)
    MI.import_bundle(b, s2, now=NOW + timedelta(days=1))
    t1, t2 = tree(s1), tree(s2)
    t1.pop("journal.jsonl"), t2.pop("journal.jsonl")     # only the journal records the time
    assert t1 == t2


def test_a_contiguous_follow_up_bundle_extends_the_series(env):
    MI.import_bundle(exp_bundle(env, days=EXP_DAYS[:4]), env["state"], now=NOW)
    out = MI.import_bundle(exp_bundle(env, "b2", days=EXP_DAYS[4:]), env["state"], now=NOW)
    assert out["status"] == "ACCEPTED"
    st = MI.status(env["state"], now=NOW)
    a = st["roles"]["EXPLORATION"]["series"]["ZZAUSDT"]
    assert (a["bars"], a["first_date"], a["last_date"]) == (7, "2024-12-25", "2024-12-31")
    one = str(env["tmp"] / "one")
    MI.import_bundle(exp_bundle(env, "all"), one, now=NOW)
    assert MI.IntakeState(one).read_series("EXPLORATION", "ZZAUSDT")["csv"] == \
        MI.IntakeState(env["state"]).read_series("EXPLORATION", "ZZAUSDT")["csv"]


def test_microsecond_archives_normalise_to_the_same_bars(env):
    ms = exp_bundle(env, "ms")
    us = exp_bundle(env, "us", line=lambda s, d: kline_line(s, d, unit="us"))
    a, b = str(env["tmp"] / "sa"), str(env["tmp"] / "sb")
    assert MI.import_bundle(ms, a, now=NOW)["status"] == "ACCEPTED"
    out = MI.import_bundle(us, b, now=NOW)
    assert out["status"] == "ACCEPTED"
    assert MI.IntakeState(a).read_series("EXPLORATION", "ZZAUSDT")["csv"] == \
        MI.IntakeState(b).read_series("EXPLORATION", "ZZAUSDT")["csv"]


def test_the_published_header_line_is_accepted(env):
    b = exp_bundle(env, line=lambda s, d: MI.ARCHIVE_HEADER + "\n" + kline_line(s, d))
    assert MI.import_bundle(b, env["state"], now=NOW)["status"] == "ACCEPTED"


# ======================================================================== rejections are whole-bundle and recorded
def _rejected(env, b, *want, now=NOW):
    out = MI.import_bundle(b, env["state"], now=now)
    assert out["status"] == "REJECTED" and out["exit_code"] == 2, out
    assert set(want) <= set(codes(out)), codes(out)
    st = MI.status(env["state"], now=now)
    assert st["roles"] == {} and st["batches"]["accepted"] == 0, "nothing from a rejected bundle is accepted"
    return out


def test_a_tampered_archive_fails_its_published_checksum(env):
    b = exp_bundle(env)
    p = os.path.join(b, "ZZAUSDT", "ZZAUSDT-1d-2024-12-27.zip")
    data = bytearray(open(p, "rb").read())
    data[-30] ^= 1
    open(p, "wb").write(bytes(data))
    out = _rejected(env, b, "CHECKSUM_MISMATCH")
    rec = json.load(open(os.path.join(env["state"], "rejections", out["rejection_sha256"] + ".json")))
    assert rec["problems"] == out["problems"] and rec["input_sha256"] == out["input_sha256"]
    assert os.path.exists(os.path.join(env["state"], "raw", out["input_sha256"])), "the manifest is kept for audit"
    assert not [f for f in os.listdir(os.path.join(env["state"], "raw")) if f != out["input_sha256"]]


def test_an_identical_rejection_is_recorded_once(env):
    b = exp_bundle(env, manifest_over={"retrieved_by": ""})
    _rejected(env, b, "MANIFEST_SCHEMA")
    before = tree(env["state"])
    again = MI.import_bundle(b, env["state"], now=NOW)
    assert again["rejection_recorded"] == "identical rejection already recorded"
    assert tree(env["state"]) == before
    assert MI.status(env["state"], now=NOW)["batches"]["rejected"] == 1


def test_manifest_hash_and_checksum_file_problems(env):
    _rejected(env, exp_bundle(env, "h", entry_over=lambda e: dict(e, sha256="0" * 64)), "MANIFEST_HASH_MISMATCH")
    _rejected(env, exp_bundle(env, "c1", checksum_override=lambda s, d, h: f"{h} {s}-1d-{d}.zip\n"),
              "CHECKSUM_FILE_MALFORMED")
    _rejected(env, exp_bundle(env, "c2", checksum_override=lambda s, d, h: f"{h}  OTHER.zip\n"),
              "CHECKSUM_FILE_MALFORMED")
    _rejected(env, exp_bundle(env, "c3", checksum_override=lambda s, d, h: f"{h}  {s}-1d-{d}.zip\n{h}  x\n"),
              "CHECKSUM_FILE_MALFORMED")


@pytest.mark.parametrize("bad", ["../ZZAUSDT/ZZAUSDT-1d-2024-12-25.zip", "/abs/ZZAUSDT-1d-2024-12-25.zip",
                                 "ZZAUSDT\\ZZAUSDT-1d-2024-12-25.zip", "x/ZZAUSDT/ZZAUSDT-1d-2024-12-25.zip",
                                 "ZZAUSDT/ZZBUSDT-1d-2024-12-25.zip", "C:/ZZAUSDT/ZZAUSDT-1d-2024-12-25.zip"])
def test_unsafe_archive_paths_are_refused(env, bad):
    def over(e):
        return dict(e, archive=bad, checksum=bad + ".CHECKSUM") if e["date"] == "2024-12-25" and \
            e["symbol"] == "ZZAUSDT" else e
    _rejected(env, exp_bundle(env, entry_over=over), "UNSAFE_PATH")


def test_unlisted_and_missing_files_are_refused(env):
    b = exp_bundle(env)
    open(os.path.join(b, "ZZAUSDT", "notes.txt"), "w").write("extra")
    _rejected(env, b, "UNLISTED_FILE")
    b2 = exp_bundle(env, "b2")
    os.remove(os.path.join(b2, "ZZBUSDT", "ZZBUSDT-1d-2024-12-28.zip"))
    _rejected(env, b2, "MISSING_FILE")


def test_links_inside_the_bundle_are_refused(env):
    b = exp_bundle(env, syms=("ZZAUSDT",))
    target = os.path.join(b, "ZZAUSDT", "ZZAUSDT-1d-2024-12-31.zip")
    moved = str(env["tmp"] / "outside.zip")
    shutil.move(target, moved)
    try:
        os.symlink(moved, target)
    except (OSError, NotImplementedError):
        pytest.skip("this account cannot create symbolic links")
    _rejected(env, b, "UNSAFE_PATH")


@pytest.mark.skipif(os.name != "nt", reason="directory junctions are a Windows feature")
def test_a_junctioned_symbol_folder_is_refused(env):
    import _winapi
    b = exp_bundle(env, syms=("ZZAUSDT",))
    outside = str(env["tmp"] / "outside")
    shutil.move(os.path.join(b, "ZZAUSDT"), outside)
    _winapi.CreateJunction(outside, os.path.join(b, "ZZAUSDT"))
    out = _rejected(env, b, "UNSAFE_PATH")
    assert not os.path.exists(os.path.join(env["state"], "batches"))


def test_an_unknown_header_line_is_refused(env):
    _rejected(env, exp_bundle(env, line=lambda s, d: "time,o,h,l,c,v,ct,qv,n,tb,tq,x\n" + kline_line(s, d)),
              "CSV_MALFORMED")


@pytest.mark.parametrize("over,code", [
    ({"requested_role": "CONFIRMATORY"}, "MANIFEST_SCHEMA"),
    ({"interval": "1h"}, "MANIFEST_SCHEMA"),
    ({"quote": "BTC"}, "MANIFEST_SCHEMA"),
    ({"retrieval_method": "api"}, "MANIFEST_SCHEMA"),
    ({"operator_statement": "edited a bit"}, "MANIFEST_SCHEMA"),
    ({"archive_base_url": "http://example.com/"}, "MANIFEST_SCHEMA"),
    ({"retrieved_at": "2026-11-08T09:00:00"}, "MANIFEST_SCHEMA"),
    ({"retrieved_at": "2027-01-01T00:00:00+00:00"}, "MANIFEST_SCHEMA"),
    ({"unexpected": 1}, "MANIFEST_SCHEMA"),
])
def test_manifest_schema_is_strict(env, over, code):
    _rejected(env, exp_bundle(env, manifest_over=over), code)


def test_malformed_json_and_duplicate_keys_are_refused(env):
    b = exp_bundle(env)
    p = os.path.join(b, MI.MANIFEST_NAME)
    text = open(p).read()
    open(p, "w").write(text.replace('"quote": "USDT"', '"quote": "USDT", "quote": "USDT"', 1))
    _rejected(env, b, "MANIFEST_SCHEMA")
    open(p, "w").write(text[:-20])
    _rejected(env, b, "MANIFEST_SCHEMA")


def test_duplicate_entries_are_refused(env):
    b = exp_bundle(env, syms=("ZZAUSDT",))
    p = os.path.join(b, MI.MANIFEST_NAME)
    m = json.load(open(p))
    m["files"].append(dict(m["files"][0]))
    json.dump(m, open(p, "w"))
    _rejected(env, b, "DUPLICATE_ENTRY")


@pytest.mark.parametrize("over,code", [
    ({"open": "abc"}, "CSV_MALFORMED"),
    ({"open": "-1"}, "CSV_MALFORMED"),
    ({"open": "1e3"}, "CSV_MALFORMED"),
    ({"high": "1.00"}, "CSV_MALFORMED"),                         # high below open/close
    ({"taker_buy_volume": "99999"}, "CSV_MALFORMED"),
    ({"open_time": 1735084800}, "TIMESTAMP_UNIT_AMBIGUOUS"),     # seconds
    ({"close_time": 1735171199999999}, "TIMESTAMP_UNIT_AMBIGUOUS"),   # mixed units
    ({"close_time": 1735171199998}, "MISALIGNED"),
    ({"open_time": 1735171200000, "close_time": 1735257599999}, "MISALIGNED"),   # the next day's bar
])
def test_malformed_bars_are_refused(env, over, code):
    def line(s, d):
        return kline_line(s, d, **over) if (s, d) == ("ZZAUSDT", EXP_DAYS[0]) else kline_line(s, d)
    _rejected(env, exp_bundle(env, line=line), code)


def test_an_archive_with_two_bars_or_wrong_members_is_refused(env):
    _rejected(env, exp_bundle(env, "two", line=lambda s, d: kline_line(s, d) + "\n" + kline_line(s, d)),
              "CSV_MALFORMED")
    _rejected(env, exp_bundle(env, "member", zip_override=lambda s, d: make_zip("../evil.csv", b"x\n")),
              "ARCHIVE_MALFORMED")
    _rejected(env, exp_bundle(env, "extra", zip_override=lambda s, d: make_zip(
        f"{s}-1d-{d}.csv", (kline_line(s, d) + "\n").encode(), {"more.csv": b"1\n"})), "ARCHIVE_MALFORMED")
    _rejected(env, exp_bundle(env, "notzip", zip_override=lambda s, d: b"PK not really a zip"), "ARCHIVE_MALFORMED")
    bomb = make_zip("ZZAUSDT-1d-2024-12-25.csv", b"0" * (MI.MAX_MEMBER_BYTES + 1))
    _rejected(env, exp_bundle(env, "bomb", zip_override=lambda s, d: bomb if (s, d) == ("ZZAUSDT", EXP_DAYS[0])
                              else None), "ARCHIVE_MALFORMED")


def test_a_bar_must_be_complete_before_retrieval_and_now(env):
    _rejected(env, exp_bundle(env, retrieved_at="2024-12-31T12:00:00+00:00"), "INCOMPLETE_BAR")
    _rejected(env, exp_bundle(env, "b2"), "INCOMPLETE_BAR", now=datetime(2024, 12, 31, 23, tzinfo=UTC))


# ======================================================================== gaps, overlaps and conflicts
def test_a_gap_inside_a_bundle_is_refused_never_filled(env):
    _rejected(env, exp_bundle(env, days=EXP_DAYS[:3] + EXP_DAYS[4:]), "GAP")


def test_a_follow_up_must_start_the_day_after_the_accepted_bars(env):
    MI.import_bundle(exp_bundle(env, days=EXP_DAYS[:3]), env["state"], now=NOW)
    out = MI.import_bundle(exp_bundle(env, "late", days=EXP_DAYS[4:]), env["state"], now=NOW)
    assert out["status"] == "REJECTED" and codes(out) == ["GAP"]
    out = MI.import_bundle(exp_bundle(env, "over", days=EXP_DAYS[2:]), env["state"], now=NOW)
    assert out["status"] == "REJECTED" and "OVERLAP" in codes(out)


def test_a_different_archive_for_an_accepted_day_is_a_conflict(env):
    MI.import_bundle(exp_bundle(env, days=EXP_DAYS[:3]), env["state"], now=NOW)
    out = MI.import_bundle(exp_bundle(env, "other", days=EXP_DAYS[2:], line=lambda s, d: kline_line(
        s, d, volume="999.00000000", taker_buy_volume="1.0")), env["state"], now=NOW)
    assert out["status"] == "REJECTED" and "CONFLICT" in codes(out)
    assert MI.status(env["state"], now=NOW)["roles"]["EXPLORATION"]["series"]["ZZAUSDT"]["bars"] == 3


# ======================================================================== role windows and leakage
def test_consumed_window_data_is_never_imported(env):
    days = [date(2025, 6, 1), date(2025, 6, 2)]
    _rejected(env, make_bundle(str(env["tmp"] / "c"), "EXPLORATION", {"ZZAUSDT": days}), "ROLE_CONSUMED")
    _rejected(env, make_bundle(str(env["tmp"] / "c2"), "CONSUMED", {"ZZAUSDT": days}), "ROLE_CONSUMED")


def test_a_bundle_crossing_the_exploration_boundary_is_refused(env):
    days = [date(2024, 12, 31), date(2025, 1, 1)]
    _rejected(env, make_bundle(str(env["tmp"] / "x"), "EXPLORATION", {"ZZAUSDT": days},
                               retrieved_at="2026-11-08T09:00:00+00:00"), "ROLE_CONSUMED")


def test_exploration_bars_cannot_be_imported_as_fresh_data(env):
    later = datetime(2027, 2, 1, tzinfo=UTC)
    _rejected(env, make_bundle(str(env["tmp"] / "w"), "WARMUP", {"ZZAUSDT": EXP_DAYS},
                               retrieved_at="2027-01-31T00:00:00+00:00"), "ROLE_LEAKAGE", now=later)


def test_fresh_data_is_refused_today(env):
    days = [date(2027, 1, 1), date(2027, 1, 2)]
    out = _rejected(env, make_bundle(str(env["tmp"] / "w"), "WARMUP", {"ZZAUSDT": days}),
                    "NOT_YET_ELIGIBLE", "CALIBRATION_MISSING", "INCOMPLETE_BAR")
    assert out["exit_code"] == 2
    out = _rejected(env, make_bundle(str(env["tmp"] / "h"), "HOLDOUT", {"ZZAUSDT": [date(2027, 5, 1)]}),
                    "NOT_YET_ELIGIBLE", "CALIBRATION_MISSING")


# ======================================================================== calibration
def test_fresh_data_needs_a_pinned_calibration(env):
    later = datetime(2027, 2, 1, tzinfo=UTC)
    days = [date(2027, 1, 1) + timedelta(days=i) for i in range(31)]
    b = make_bundle(str(env["tmp"] / "w"), "WARMUP", {"ZZAUSDT": days}, retrieved_at="2027-02-01T00:00:00+00:00")
    out = _rejected(env, b, "CALIBRATION_MISSING", now=later)
    assert codes(out) == ["CALIBRATION_MISSING"]
    pin = MI.pin_calibration(make_calibration(str(env["tmp"] / "cal")), env["state"],
                             now=datetime(2026, 12, 15, tzinfo=UTC))
    assert pin["status"] == "PINNED"
    assert MI.import_bundle(b, env["state"], now=later)["status"] == "ACCEPTED"
    st = MI.status(env["state"], now=later)
    assert st["calibration"]["sha256"] == pin["calibration_sha256"]
    assert st["roles"]["WARMUP"]["series"]["ZZAUSDT"]["warmup_complete"] is False


@pytest.mark.parametrize("over,code", [
    (lambda r: r["components"]["spread"].update(status="ASSUMED"), "CALIBRATION_NOT_CALIBRATED"),
    (lambda r: r["components"]["fee"].update(status="ASSUMED"), "CALIBRATION_NOT_CALIBRATED"),
    (lambda r: r["components"]["fee"].update(parameters={"taker": 0}), "CALIBRATION_SCHEMA"),
    (lambda r: r["components"]["fee"].update(parameters={}), "CALIBRATION_SCHEMA"),
    (lambda r: r["components"].pop("slippage"), "CALIBRATION_SCHEMA"),
    (lambda r: r["components"]["slippage"].update(data_role="WARMUP"), "CALIBRATION_DATA_ROLE"),
    (lambda r: r["components"]["spread"].update(data_window=["2024-01-01", "2025-03-01"]), "CALIBRATION_DATA_ROLE"),
    (lambda r: r["components"]["spread"]["evidence"][0].update(sha256="0" * 64), "CALIBRATION_EVIDENCE"),
    (lambda r: r["components"]["spread"].update(evidence=[]), "CALIBRATION_EVIDENCE"),
    (lambda r: r["components"]["fee"]["evidence"][0].update(path="../x.txt"), "UNSAFE_PATH"),
    (lambda r: r.update(fee_basis="vip_tier"), "CALIBRATION_SCHEMA"),
])
def test_calibration_fails_closed(env, over, code):
    out = MI.pin_calibration(make_calibration(str(env["tmp"] / "cal"), over=over), env["state"],
                             now=datetime(2026, 12, 15, tzinfo=UTC))
    assert out["status"] == "REJECTED" and code in codes(out), codes(out)
    assert MI.status(env["state"], now=NOW)["calibration"]["pinned"] is False


def test_the_pinned_calibration_is_immutable(env):
    t = datetime(2026, 12, 15, tzinfo=UTC)
    a = make_calibration(str(env["tmp"] / "a"))
    assert MI.pin_calibration(a, env["state"], now=t)["status"] == "PINNED"
    before = tree(env["state"])
    assert MI.pin_calibration(a, env["state"], now=t)["status"] == "ALREADY_PINNED"
    assert tree(env["state"]) == before
    b = make_calibration(str(env["tmp"] / "b"), over=lambda r: r["components"]["fee"].update(parameters={"t": 0.7}))
    out = MI.pin_calibration(b, env["state"], now=t)
    assert out["status"] == "REJECTED" and "CHANGED_IMMUTABLE_INPUT" in codes(out)


def test_calibration_cannot_be_pinned_once_the_holdout_starts(env):
    out = MI.pin_calibration(make_calibration(str(env["tmp"] / "c")), env["state"],
                             now=datetime(2027, 5, 1, tzinfo=UTC))
    assert out["status"] == "REJECTED" and "CALIBRATION_TOO_LATE" in codes(out)


# ======================================================================== warm-up and holdout separation
@pytest.fixture
def fresh(env):
    """Simulated future (fixture symbols only): calibration, a full 120-bar warm-up, then the first holdout days."""
    MI.import_bundle(exp_bundle(env), env["state"], now=NOW)
    MI.pin_calibration(make_calibration(str(env["tmp"] / "cal")), env["state"], now=datetime(2026, 12, 15, tzinfo=UTC))
    warm = [date(2027, 1, 1) + timedelta(days=i) for i in range(120)]
    w = MI.import_bundle(make_bundle(str(env["tmp"] / "warm"), "WARMUP", {s: warm for s in SYMS},
                                     retrieved_at="2027-05-01T01:00:00+00:00"), env["state"],
                         now=datetime(2027, 5, 1, 2, tzinfo=UTC))
    assert w["status"] == "ACCEPTED", w
    return env


def test_holdout_continues_a_full_warm_up_and_stays_sealed(fresh):
    env, later = fresh, datetime(2027, 5, 4, tzinfo=UTC)
    hold = [date(2027, 5, 1) + timedelta(days=i) for i in range(3)]
    out = MI.import_bundle(make_bundle(str(env["tmp"] / "hold"), "HOLDOUT", {s: hold for s in SYMS},
                                       retrieved_at="2027-05-04T00:00:00+00:00"), env["state"], now=later)
    assert out["status"] == "ACCEPTED", out
    st = MI.status(env["state"], now=later)
    assert set(st["roles"]) == {"EXPLORATION", "WARMUP", "HOLDOUT"}
    assert st["roles"]["WARMUP"]["series"]["ZZAUSDT"]["warmup_complete"] is True
    assert st["roles"]["WARMUP"]["bars"] == 240 and st["roles"]["HOLDOUT"]["bars"] == 6
    fps = {r: st["roles"][r]["series"]["ZZAUSDT"]["fingerprint"] for r in st["roles"]}
    assert len(set(fps.values())) == 3
    state = MI.IntakeState(env["state"])
    exp = RD.csv_to_rows(state.read_series("EXPLORATION", "ZZAUSDT")["csv"])
    warm = RD.csv_to_rows(state.read_series("WARMUP", "ZZAUSDT")["csv"])
    ms = lambda y, m, d: int(datetime(y, m, d, tzinfo=UTC).timestamp()) * 1000   # noqa: E731
    assert max(r["created_at"] for r in exp) < ms(2025, 1, 1) and min(r["created_at"] for r in warm) == ms(2027, 1, 1)
    assert max(r["created_at"] for r in warm) == ms(2027, 4, 30) < ms(2027, 5, 1)
    with pytest.raises(MI.Refusal) as e:
        state.read_series("HOLDOUT", "ZZAUSDT")
    assert e.value.code == "HOLDOUT_SEALED"
    for role in ("CONSUMED", "SYNTHETIC"):
        with pytest.raises(MI.Refusal):
            state.read_series(role, "ZZAUSDT")


def test_holdout_must_start_on_may_first_after_the_warm_up(fresh):
    env, later = fresh, datetime(2027, 5, 10, tzinfo=UTC)
    out = MI.import_bundle(make_bundle(str(env["tmp"] / "h"), "HOLDOUT", {"ZZAUSDT": [date(2027, 5, 3)]},
                                       retrieved_at="2027-05-09T00:00:00+00:00"), env["state"], now=later)
    assert out["status"] == "REJECTED" and codes(out) == ["GAP"]


def test_holdout_is_refused_before_may_first(fresh):
    env = fresh
    out = MI.import_bundle(make_bundle(str(env["tmp"] / "h"), "HOLDOUT", {"ZZAUSDT": [date(2027, 5, 1)]},
                                       retrieved_at="2027-04-30T23:00:00+00:00"), env["state"],
                           now=datetime(2027, 4, 30, 23, 30, tzinfo=UTC))
    assert "NOT_YET_ELIGIBLE" in codes(out) and "INCOMPLETE_BAR" in codes(out)


def test_warm_up_data_cannot_enter_a_holdout_bundle(fresh):
    env = fresh
    out = MI.import_bundle(make_bundle(str(env["tmp"] / "h"), "HOLDOUT",
                                       {"ZZAUSDT": [date(2027, 4, 30), date(2027, 5, 1)]},
                                       retrieved_at="2027-05-03T00:00:00+00:00"), env["state"],
                           now=datetime(2027, 5, 3, tzinfo=UTC))
    assert "ROLE_LEAKAGE" in codes(out)


# ======================================================================== integrity and changed inputs
def test_tampering_with_accepted_state_refuses_everything(env):
    MI.import_bundle(exp_bundle(env), env["state"], now=NOW)
    res = [os.path.join(d, f) for d, _, fs in os.walk(os.path.join(env["state"], "batches")) for f in fs
           if f.endswith(".csv")][0]
    open(res, "ab").write(b"1,1,1,1,1,1\n")
    st = MI.status(env["state"], now=NOW)
    assert st["status"] == "INTEGRITY_FAILURE" and st["exit_code"] == 15
    with pytest.raises(MI.Refusal):
        MI.import_bundle(exp_bundle(env, "b2"), env["state"], now=NOW)


def test_a_changed_raw_archive_is_caught_by_full_verify(env):
    b = exp_bundle(env)
    MI.import_bundle(b, env["state"], now=NOW)
    sha = json.load(open(os.path.join(b, MI.MANIFEST_NAME)))["files"][0]["sha256"]
    p = os.path.join(env["state"], "raw", sha)
    os.chmod(p, 0o666)
    open(p, "wb").write(b"replaced")
    assert MI.status(env["state"], now=NOW)["status"] == "OK"        # the light check sees the file exists
    v = MI.status(env["state"], now=NOW, full=True)
    assert v["status"] == "INTEGRITY_FAILURE" and v["exit_code"] == 15


def test_full_verify_re_derives_every_segment(env):
    MI.import_bundle(exp_bundle(env), env["state"], now=NOW)
    v = MI.status(env["state"], now=NOW, full=True)
    assert v["status"] == "OK" and v["command"] == "verify"


def test_an_edited_journal_breaks_the_chain(env):
    MI.import_bundle(exp_bundle(env, days=EXP_DAYS[:3]), env["state"], now=NOW)
    MI.import_bundle(exp_bundle(env, "b2", days=EXP_DAYS[3:]), env["state"], now=NOW)
    p = os.path.join(env["state"], "journal.jsonl")
    lines = open(p, "rb").read().split(b"\n")
    lines[0] = lines[0].replace(b"\"time\":\"2026", b"\"time\":\"2025")
    open(p, "wb").write(b"\n".join(lines))
    assert MI.status(env["state"], now=NOW)["status"] == "INTEGRITY_FAILURE"


def test_a_changed_policy_is_refused(env, monkeypatch):
    MI.import_bundle(exp_bundle(env), env["state"], now=NOW)
    monkeypatch.setitem(MI.POLICY, "holdout_from", "2027-06-01T00:00:00Z")
    st = MI.status(env["state"], now=NOW)
    assert st["status"] == "POLICY_CHANGED" and st["exit_code"] == 15
    with pytest.raises(MI.Refusal) as e:
        MI.import_bundle(exp_bundle(env, "b2"), env["state"], now=NOW)
    assert e.value.code == "POLICY_CHANGED"


def test_an_interrupted_import_is_completed_by_a_retry(env, monkeypatch):
    b = exp_bundle(env)
    real = MI.IntakeState._append

    def crash(self, event, now, **data):
        if event == "BATCH_ACCEPTED":
            raise KeyboardInterrupt("simulated crash before the commit line")
        return real(self, event, now, **data)
    monkeypatch.setattr(MI.IntakeState, "_append", crash)
    with pytest.raises(KeyboardInterrupt):
        MI.import_bundle(b, env["state"], now=NOW)
    monkeypatch.setattr(MI.IntakeState, "_append", real)
    st = MI.status(env["state"], now=NOW)
    assert st["batches"]["accepted"] == 0 and st["notes"], "uncommitted files are not counted"
    out = MI.import_bundle(b, env["state"], now=NOW)
    assert out["status"] == "ACCEPTED"
    clean = str(env["tmp"] / "clean")
    MI.import_bundle(b, clean, now=NOW)
    t1, t2 = tree(env["state"]), tree(clean)
    t1.pop("journal.jsonl"), t2.pop("journal.jsonl")
    assert t1 == t2
    assert MI.status(env["state"], now=NOW)["notes"] == []


@pytest.mark.parametrize("rel", ["state/shadow/x", "state/research_engine/x", "data/historical/x", "research/x",
                                 "core/x", "logs/x"])
def test_the_state_folder_may_not_be_inside_protected_locations(rel):
    with pytest.raises(MI.Refusal) as e:
        MI.IntakeState(os.path.join(APP, *rel.split("/")))
    assert e.value.code == "STATE_UNSAFE"


def test_the_bundle_and_state_may_not_overlap(env):
    b = exp_bundle(env)
    out = MI.preflight(b, os.path.join(b, "state"), now=NOW)
    assert out["status"] == "PREFLIGHT_REJECTED" and codes(out) == ["UNSAFE_PATH"]


def test_the_default_state_folder_is_outside_protected_state():
    root = MI.default_state_dir() if not os.environ.get("OF2_STATE_DIR") else os.path.join(APP, "state",
                                                                                           "market_intake")
    assert os.path.basename(root) == "market_intake"
    for protected in ("shadow", "shadow_experimental", "forward_deployments", "research_engine"):
        assert os.path.join("state", protected) not in root


# ======================================================================== command line and status
def _cli(*args):
    p = subprocess.run([sys.executable, "-m", "core.market_intake", *args], cwd=APP, capture_output=True, text=True,
                       timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    return p


def test_the_command_line_reports_machine_readable_status_and_exit_codes(env):
    b = exp_bundle(env)
    st = env["state"]
    p = _cli("--state-dir", st, "preflight", "--bundle", b)
    assert p.returncode == 0 and json.loads(p.stdout)["status"] == "PREFLIGHT_OK"
    p = _cli("--state-dir", st, "import", "--bundle", b)
    assert p.returncode == 0 and json.loads(p.stdout)["status"] == "ACCEPTED"
    p = _cli("--state-dir", st, "import", "--bundle", b)
    assert p.returncode == 0 and json.loads(p.stdout)["status"] == "ALREADY_ACCEPTED"
    bad = exp_bundle(env, "bad", days=EXP_DAYS[:2] + EXP_DAYS[3:])
    p = _cli("--state-dir", str(env["tmp"] / "s2"), "import", "--bundle", bad)
    assert p.returncode == 2 and json.loads(p.stdout)["status"] == "REJECTED"
    p = _cli("--state-dir", st, "status")
    j = json.loads(p.stdout)
    assert p.returncode == 0 and j["status"] == "OK" and j["eligibility"]["fresh_data_open"] is False
    p = _cli("--state-dir", st, "status", "--format", "md")
    assert p.returncode == 0 and p.stdout.startswith("# Market intake status: OK")
    assert "EXPLORATION: 2 symbols, 14 bars" in p.stdout
    p = _cli("--state-dir", st, "verify")
    assert p.returncode == 0 and json.loads(p.stdout)["status"] == "OK"
    p = _cli("--state-dir", st, "fetch")
    assert p.returncode == 15 and json.loads(p.stdout)["problems"][0]["code"] == "USAGE"
    p = _cli("--state-dir", os.path.join(APP, "state", "shadow", "x"), "status")
    assert p.returncode == 15 and json.loads(p.stdout)["problems"][0]["code"] == "STATE_UNSAFE"


def test_the_command_line_refuses_fresh_data_on_the_real_clock(env):
    b = make_bundle(str(env["tmp"] / "w"), "WARMUP", {"ZZAUSDT": [date(2027, 1, 1)]})
    p = _cli("--state-dir", env["state"], "import", "--bundle", b)
    out = json.loads(p.stdout)
    assert p.returncode == 2 and "NOT_YET_ELIGIBLE" in codes(out)


# ======================================================================== isolation
def test_the_module_has_no_network_trading_or_scheduler_imports():
    tree_ = ast.parse(open(os.path.join(APP, "core", "market_intake.py"), encoding="utf-8").read())
    names = [a.name for n in ast.walk(tree_) if isinstance(n, ast.Import) for a in n.names] + \
        [n.module or "" for n in ast.walk(tree_) if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if n.split(".")[0] in ("socket", "requests", "urllib", "urllib3", "http", "ssl",
                                                       "ccxt", "websocket", "websockets", "subprocess", "asyncio",
                                                       "sched", "threading", "anthropic", "openai")]
    assert {n for n in names if n.startswith("core")} <= {"core.research_engine", "core.research_engine.jobs"}


def test_loading_the_module_pulls_in_no_live_code():
    p = subprocess.run([sys.executable, "-c", "import json, sys; import core.market_intake; "
                        "print(json.dumps(sorted(sys.modules)))"], cwd=APP, capture_output=True, text=True,
                       timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    loaded = json.loads(p.stdout)
    assert not [m for m in loaded if m.startswith(("core.trade_execution", "core.paper_trader", "core.coinex_client",
                                                   "core.stats", "core.history", "core.live_data", "core.venues",
                                                   "core.safety", "core.universe_comparison"))
                or m.split(".")[0] in ("requests", "urllib3", "ccxt", "websockets", "streamlit")]


def test_nothing_outside_the_tests_imports_the_intake():
    hits = []
    for d, dirs, files in os.walk(APP):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            path = os.path.join(d, fn)
            if fn.endswith(".py") and path != os.path.join(APP, "core", "market_intake.py"):
                if "market_intake" in open(path, encoding="utf-8", errors="replace").read():
                    hits.append(os.path.relpath(path, APP).replace(os.sep, "/"))
    # approved (CAL batch): the offline cost calibration reads data only through the intake and is the one allowed
    # importer; nothing outside the tests may import the calibration module itself
    # approved (PAPER-WIRE): the paper-test input contract reads data through the intake; the evaluator names the
    # intake's source file in its pinned method-source list
    # approved (P3 DEV-ESTIMATE): the offline DEV estimate reads EXPLORATION through the intake's verified reader
    # approved (P4 ACCESS-PREP): the two-phase paper plan reads WARMUP and, once, HOLDOUT through the intake
    assert hits in ([], ["core/cost_calibration.py"],
                    ["core/cost_calibration.py", "core/paper_contract.py", "core/paper_wire.py"],
                    ["core/cost_calibration.py", "core/dev_estimate.py", "core/paper_contract.py",
                     "core/paper_wire.py"],
                    ["core/cost_calibration.py", "core/dev_estimate.py", "core/paper_access.py",
                     "core/paper_contract.py", "core/paper_wire.py"])


def test_live_trading_is_still_locked():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
