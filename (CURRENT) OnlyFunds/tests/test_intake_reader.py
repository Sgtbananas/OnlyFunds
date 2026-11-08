"""B1 intake read scaling: one verified ledger snapshot per command, every consumed series re-checked.

Fixture archives and temporary state only (``ZZ…USDT`` symbols, made-up prices). Nothing is fetched, no real archive
is read and no real holdout exists. These tests cover the per-command reader (``SeriesReader``) and its two call sites:
the cost calibration's ``run`` and the paper contract's ``load_rows`` (used by register, evaluate and verify).
"""
import json
import os
import shutil
from datetime import date

import pytest

from core import cost_calibration as CC
from core import market_intake as MI
from core import paper_contract as PC
from core.research_engine import datasets as RD
from tests.test_cost_calibration import DAYS as CAL_DAYS
from tests.test_cost_calibration import make_plan as make_cal_plan
from tests.test_market_intake import EXP_DAYS, NOW, make_bundle, tree

SYMS = tuple(f"ZZ{c}USDT" for c in "ABCDEF")


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("reader_base")
    out = MI.import_bundle(make_bundle(str(root / "bundle"), "EXPLORATION", {s: EXP_DAYS for s in SYMS}),
                           str(root / "intake"), now=NOW)
    assert out["status"] == "ACCEPTED", out
    return root


@pytest.fixture
def intake(base, tmp_path):
    """A private copy of one accepted fixture intake (6 symbols x 7 EXPLORATION days)."""
    shutil.copytree(str(base / "intake"), str(tmp_path / "intake"))
    return str(tmp_path / "intake")


@pytest.fixture
def ledger_calls(monkeypatch):
    calls = []
    real = MI.IntakeState.ledger

    def counted(self, full=False):
        calls.append(full)
        return real(self, full=full)
    monkeypatch.setattr(MI.IntakeState, "ledger", counted)
    return calls


def refused(fn, *a):
    with pytest.raises(MI.Refusal) as e:
        fn(*a)
    return e.value.code


def add_symbol(intake_dir, tmp, sym="ZZQUSDT"):
    """An import into the same intake: appends to the journal (a ledger mutation)."""
    b = make_bundle(str(tmp / f"more_{sym}"), "EXPLORATION", {sym: EXP_DAYS})
    assert MI.import_bundle(b, intake_dir, now=NOW)["status"] == "ACCEPTED"


def segment_path(intake_dir, reader, sym):
    (bsha,) = [b for b, r in reader.ledger["batches"].items() if sym in r["segments"]]
    return os.path.join(intake_dir, "batches", bsha, sym + ".csv")


# ======================================================================== one verification per command
def test_one_reader_verifies_the_ledger_once_and_reads_match_the_one_off_read(intake, ledger_calls):
    one_off = {s: MI.IntakeState(intake).read_series("EXPLORATION", s) for s in SYMS}
    assert len(ledger_calls) == len(SYMS), "the one-off read still verifies the whole ledger every time"
    del ledger_calls[:]
    reader = MI.IntakeState(intake).reader()
    got = {s: reader.read_series("EXPLORATION", s) for s in SYMS}
    reader.confirm()
    assert ledger_calls == [False, False], "one verification when the reader is made, one at confirm, none per read"
    assert got == one_off and reader.reads == len(SYMS)
    fps = MI.status(intake, now=NOW)["roles"]["EXPLORATION"]["series"]
    assert {s: got[s]["fingerprint"] for s in SYMS} == {s: fps[s]["fingerprint"] for s in SYMS}
    assert all(len(RD.csv_to_rows(got[s]["csv"])) == len(EXP_DAYS) for s in SYMS)


def test_full_verification_is_unchanged(intake):
    assert MI.status(intake, now=NOW, full=True)["exit_code"] == MI.EXIT_OK
    raw = os.path.join(intake, "raw")
    victim = sorted(os.listdir(raw))[0]
    with open(os.path.join(raw, victim), "ab") as f:
        f.write(b"x")
    out = MI.status(intake, now=NOW, full=True)
    assert out["status"] == "INTEGRITY_FAILURE" and out["exit_code"] == MI.EXIT_REFUSED


def test_each_command_makes_its_own_reader_and_none_is_cached(intake, tmp_path, ledger_calls):
    st = MI.IntakeState(intake)
    a = st.reader()
    add_symbol(intake, tmp_path)
    b = st.reader()
    assert a is not b and ("EXPLORATION", "ZZQUSDT") in b.ledger["series"]
    assert ("EXPLORATION", "ZZQUSDT") not in a.ledger["series"]
    assert refused(a.read_series, "EXPLORATION", "ZZAUSDT") == "STATE_CHANGED", "an old snapshot is never reused"
    assert b.read_series("EXPLORATION", "ZZQUSDT")["rows"] == len(EXP_DAYS)
    assert not [k for k, v in vars(st).items() if isinstance(v, (MI.SeriesReader, dict))]
    assert not [k for k, v in vars(MI).items() if isinstance(v, MI.SeriesReader)]


def test_a_confirmed_reader_is_closed(intake):
    reader = MI.IntakeState(intake).reader()
    reader.read_series("EXPLORATION", "ZZAUSDT")
    reader.confirm()
    assert refused(reader.read_series, "EXPLORATION", "ZZBUSDT") == "SNAPSHOT_CLOSED"
    assert refused(reader.confirm) == "SNAPSHOT_CLOSED"


# ======================================================================== inputs verified as they are consumed
def test_a_segment_altered_after_the_snapshot_is_refused(intake):
    reader = MI.IntakeState(intake).reader()
    path = segment_path(intake, reader, "ZZBUSDT")
    data = open(path, "rb").read()
    with open(path, "wb") as f:
        f.write(data.replace(b"1234.5", b"1234.6", 1))
    assert reader.read_series("EXPLORATION", "ZZAUSDT")["rows"] == len(EXP_DAYS)
    assert refused(reader.read_series, "EXPLORATION", "ZZBUSDT") == "STATE_INTEGRITY"


def test_a_missing_segment_or_raw_file_is_refused(intake):
    reader = MI.IntakeState(intake).reader()
    os.remove(segment_path(intake, reader, "ZZCUSDT"))
    assert refused(reader.read_series, "EXPLORATION", "ZZCUSDT") == "STATE_INTEGRITY"
    (fr,) = [x for r in reader.ledger["batches"].values() for x in r["files"]
             if x["symbol"] == "ZZDUSDT" and x["date"] == EXP_DAYS[3].isoformat()]
    os.remove(os.path.join(intake, "raw", fr["archive_sha256"]))
    assert refused(reader.read_series, "EXPLORATION", "ZZDUSDT") == "STATE_INTEGRITY"


def test_a_snapshot_inconsistent_with_the_segments_is_refused(intake):
    reader = MI.IntakeState(intake).reader()
    reader.ledger["series"][("EXPLORATION", "ZZAUSDT")]["bars"] += 1
    assert refused(reader.read_series, "EXPLORATION", "ZZAUSDT") == "STATE_INTEGRITY"
    seg = next(iter(reader.ledger["batches"].values()))["segments"]["ZZBUSDT"]
    seg["rows"] -= 1
    assert refused(reader.read_series, "EXPLORATION", "ZZBUSDT") == "STATE_INTEGRITY"
    reader.ledger["series"][("EXPLORATION", "ZZCUSDT")]["fingerprint"] = "0" * 64
    assert refused(reader.read_series, "EXPLORATION", "ZZCUSDT") == "STATE_INTEGRITY"


# ======================================================================== ledger mutation during a command
def test_an_import_during_the_command_is_refused_at_the_next_read_and_at_confirm(intake, tmp_path):
    reader = MI.IntakeState(intake).reader()
    reader.read_series("EXPLORATION", "ZZAUSDT")
    add_symbol(intake, tmp_path)
    assert refused(reader.read_series, "EXPLORATION", "ZZBUSDT") == "STATE_CHANGED"
    assert refused(reader.confirm) == "STATE_CHANGED"


def test_a_change_after_the_last_read_is_caught_by_confirm(intake, tmp_path):
    reader = MI.IntakeState(intake).reader()
    for s in SYMS:
        reader.read_series("EXPLORATION", s)
    bad = make_bundle(str(tmp_path / "bad"), "EXPLORATION", {"ZZAUSDT": EXP_DAYS})   # overlap: a rejection line
    assert MI.import_bundle(bad, intake, now=NOW)["status"] == "REJECTED"
    assert refused(reader.confirm) == "STATE_CHANGED"


def test_confirm_re_verifies_artifacts_the_command_did_not_read(intake):
    reader = MI.IntakeState(intake).reader()
    reader.read_series("EXPLORATION", "ZZAUSDT")
    (fr,) = [x for r in reader.ledger["batches"].values() for x in r["files"]
             if x["symbol"] == "ZZFUSDT" and x["date"] == EXP_DAYS[0].isoformat()]
    os.remove(os.path.join(intake, "raw", fr["checksum_sha256"]))
    assert refused(reader.confirm) == "STATE_INTEGRITY"


def test_a_policy_change_during_the_command_is_refused(intake):
    reader = MI.IntakeState(intake).reader()
    with open(os.path.join(intake, "POLICY.json"), "ab") as f:
        f.write(b" ")
    assert refused(reader.read_series, "EXPLORATION", "ZZAUSDT") == "STATE_CHANGED"


def test_a_change_while_the_snapshot_is_verified_is_refused(intake, monkeypatch):
    real = MI.IntakeState.ledger

    def racing(self, full=False):
        led = real(self, full=full)
        with open(self.journal_path, "ab") as f:      # another writer, mid-check
            f.write(b"\n")
        return led
    monkeypatch.setattr(MI.IntakeState, "ledger", racing)
    assert refused(MI.IntakeState(intake).reader) == "STATE_CHANGED"


# ======================================================================== roles and the sealed holdout
def test_roles_stay_separate_and_the_holdout_stays_sealed(intake, ledger_calls):
    reader = MI.IntakeState(intake).reader()
    assert refused(reader.read_series, "HOLDOUT", "ZZAUSDT") == "HOLDOUT_SEALED"
    assert refused(reader.read_series, "CONSUMED", "ZZAUSDT") == "ROLE_REFUSED"
    assert refused(reader.read_series, "WARMUP", "ZZAUSDT") == "NOT_FOUND"
    del ledger_calls[:]
    assert refused(MI.IntakeState(intake).read_series, "HOLDOUT", "ZZAUSDT") == "HOLDOUT_SEALED"
    assert ledger_calls == [], "the holdout is refused before any state is read"


# ======================================================================== call site: cost calibration run
@pytest.fixture
def cal_env(tmp_path):
    root = tmp_path
    out = MI.import_bundle(make_bundle(str(root / "bundle"), "EXPLORATION", {s: CAL_DAYS for s in SYMS}),
                           str(root / "intake"), now=NOW)
    assert out["status"] == "ACCEPTED", out
    return {"tmp": root, "intake": str(root / "intake"), "cal": str(root / "cal")}


def preregistered(env):
    pr = CC.preregister(make_cal_plan(env, syms=SYMS), env["intake"], env["cal"], now=NOW)
    assert pr["status"] == "PREREGISTERED", pr
    return pr["plan_sha256"]


def test_calibration_run_verifies_the_intake_ledger_once_for_all_pairs(cal_env, ledger_calls):
    sha = preregistered(cal_env)
    del ledger_calls[:]
    out = CC.run(sha, cal_env["intake"], cal_env["cal"], now=NOW)
    assert out["status"] == "COMPUTED", out
    assert ledger_calls == [False, False], f"{len(SYMS)} pairs read with one snapshot and one final check"
    rep = json.load(open(os.path.join(cal_env["cal"], "runs", sha, "report.json")))
    assert sorted(rep["pairs"]) == list(SYMS)


def test_calibration_run_refuses_an_intake_change_mid_run_and_writes_nothing(cal_env, monkeypatch):
    sha = preregistered(cal_env)
    before = tree(cal_env["cal"])
    real, seen = CC.calibrate_pair, []

    def mid_run(*a, **k):
        if not seen:
            add_symbol(cal_env["intake"], cal_env["tmp"])
        seen.append(1)
        return real(*a, **k)
    monkeypatch.setattr(CC, "calibrate_pair", mid_run)
    assert refused(CC.run, sha, cal_env["intake"], cal_env["cal"], NOW) == "STATE_CHANGED"
    assert len(seen) == 1 and tree(cal_env["cal"]) == before
    assert not os.path.exists(CC.CalibrationState(cal_env["cal"]).run_dir(sha))


def test_calibration_run_refuses_a_segment_altered_mid_run(cal_env, monkeypatch):
    sha = preregistered(cal_env)
    real, seen = CC.calibrate_pair, []

    def mid_run(*a, **k):
        if not seen:
            r = MI.IntakeState(cal_env["intake"]).reader()
            path = segment_path(cal_env["intake"], r, SYMS[-1])
            with open(path, "ab") as f:
                f.write(b"\n")
        seen.append(1)
        return real(*a, **k)
    monkeypatch.setattr(CC, "calibrate_pair", mid_run)
    assert refused(CC.run, sha, cal_env["intake"], cal_env["cal"], NOW) == "STATE_INTEGRITY"
    assert not os.path.exists(CC.CalibrationState(cal_env["cal"]).run_dir(sha))


def test_the_calibration_command_line_reports_a_mid_run_change_as_refused(cal_env, monkeypatch, capsys):
    sha = preregistered(cal_env)
    real, seen = CC.calibrate_pair, []

    def mid_run(*a, **k):
        if not seen:
            add_symbol(cal_env["intake"], cal_env["tmp"])
        seen.append(1)
        return real(*a, **k)
    monkeypatch.setattr(CC, "calibrate_pair", mid_run)
    code = CC.main(["--state-dir", cal_env["cal"], "run", "--plan", sha, "--intake-state", cal_env["intake"]])
    out = json.loads(capsys.readouterr().out)
    assert code == MI.EXIT_REFUSED and out["status"] == "REFUSED" and out["problems"][0]["code"] == "STATE_CHANGED"


# ======================================================================== call site: paper load_rows
def fixture_plan(intake_dir):
    fps = MI.status(intake_dir, now=NOW)["roles"]["EXPLORATION"]["series"]
    return {"universe": {"symbols": {s: fps[s]["fingerprint"] for s in SYMS}},
            "protocol": {"warmup_first": EXP_DAYS[0].isoformat()}}


def test_paper_load_rows_verifies_the_ledger_once_for_all_pairs(intake, ledger_calls):
    plan = fixture_plan(intake)
    del ledger_calls[:]
    rows = PC.load_rows(plan, intake, EXP_DAYS[-1])
    assert ledger_calls == [False, False]
    assert sorted(rows) == list(SYMS) and all(len(r) == len(EXP_DAYS) for r in rows.values())
    early = PC.load_rows(plan, intake, EXP_DAYS[2])
    assert all(r[-1]["created_at"] == PC.day_ms(EXP_DAYS[2]) for r in early.values()), "never later than through"


def test_paper_load_rows_refuses_a_mismatch_or_a_mid_read_change(intake, tmp_path, monkeypatch):
    plan = fixture_plan(intake)
    plan["universe"]["symbols"]["ZZCUSDT"] = "0" * 64
    assert refused(PC.load_rows, plan, intake, EXP_DAYS[-1]) == "INPUT_MISMATCH"
    plan = fixture_plan(intake)
    real, seen = MI.SeriesReader.read_series, []

    def mid_read(self, role, symbol):
        out = real(self, role, symbol)
        if not seen:
            add_symbol(intake, tmp_path)
        seen.append(symbol)
        return out
    monkeypatch.setattr(MI.SeriesReader, "read_series", mid_read)
    assert refused(PC.load_rows, plan, intake, EXP_DAYS[-1]) == "STATE_CHANGED"
    assert seen == ["ZZAUSDT"]


def test_the_live_lock_is_unchanged():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
    assert date(2027, 5, 1) == MI.HOLDOUT_FIRST and PC.REAL_CONFIRMATORY_ACCESS is False
