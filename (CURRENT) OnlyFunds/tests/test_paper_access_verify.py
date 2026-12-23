"""P5A: the independent two-phase verifier, on the P4 synthetic fixtures with a simulated UTC clock.

The world (fixture symbols, seeded walks, EXPLORATION 2024, warm-up 2027-01-01..04-30, holdout from 2027-05-01) is the
P4 test world, built afresh in temporary folders for each suite run. Forgeries that keep every hash and the journal chain
consistent are made by rewriting the chain, so only recalculation (or a cross-record link) can catch them. Nothing is
fetched, no real data exists and production real access stays disabled.
"""
import builtins
import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from core import cost_calibration as CC
from core import market_intake as MI
from core import paper_access as A
from core import paper_access_verify as V
from core import paper_contract as PC
from core.research_engine.jobs import GENESIS, canonical, digest_line
from tests.shared_fixture import shared
from tests.test_market_intake import tree
from tests.test_paper_access import (DUE, HOLD, NORMAL, T_EVAL, T_HOLD, UTC, approval, copy_state,  # noqa: F401
                                     imp, world, write_approval)

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def evaluated(world, tmp_path_factory):
    """The world with plan A evaluated once. Tests get private copies (``done``); this one must never change."""
    def build(root):
        e = {"intake": copy_state(world["intake2"], str(root / "intake")),
             "access": copy_state(world["accessA1"], str(root / "access"))}
        e["eval"] = A.evaluate(world["A"], world["anchorA"], e["intake"], world["cal"], e["access"], now=T_EVAL)
        assert e["eval"]["status"] == "EVALUATED", e["eval"]
        e["trees"] = {k: tree(e[k]) for k in ("intake", "access")}
        return e
    e = shared("access_evaluated", build, tmp_path_factory)
    yield e
    assert {k: tree(e[k]) for k in e["trees"]} == e["trees"], "the evaluated states are only ever copied, never changed"


@pytest.fixture
def done(world, evaluated, tmp_path):
    """A private copy of the world with plan A evaluated once."""
    e = dict(world, tmp=tmp_path)
    for k in ("intake", "access"):
        e[k] = copy_state(evaluated[k], str(tmp_path / k))
    e["eval"] = copy.deepcopy(evaluated["eval"])
    return e


def verify(e, anchor="default", intake=None, access=None):
    return V.verify(e["A"], intake or e["intake"], e["cal"], access or e["access"],
                    e["anchorA"] if anchor == "default" else anchor, now=T_EVAL)


def failed(out):
    return out["failed_checks"]


def _norm(path):
    return os.path.normcase(os.path.abspath(str(path)))


OWN = _norm(os.path.join(APP, "core", "paper_access_verify.py"))


class Spy:
    """Every file opened, every source hashed and every calibration or intake ledger read, while active."""

    def __init__(self):
        self.opens, self.calls, self.shared = [], [], []

    def reset(self):
        self.opens, self.calls, self.shared = [], [], []

    def outside_all(self, *roots):
        rs = [_norm(r) for r in roots]
        return [x for x in self.opens if x != OWN and not any(x == r or x.startswith(r + os.sep) for r in rs)]

    def dependent(self):
        return list(self.calls)

    def outside(self, root):
        r = _norm(root) if root else None
        return [x for x in self.opens if x != OWN and not (r and (x == r or x.startswith(r + os.sep)))]

    def under(self, root):
        r = _norm(root)
        return [x for x in self.opens if x == r or x.startswith(r + os.sep)]

    def artifacts(self, root):
        return [x for x in self.under(root) if not x.endswith("journal.jsonl")]


@pytest.fixture
def spy(monkeypatch):
    """Records every file opened for reading at the real open boundary (builtins.open and io.open), every source
    hashed, the verifier's own intake and calibration replays, and any call into a shared state reader."""
    sp = Spy()
    real_open, real_src = builtins.open, V.source_sha256
    real_intake, real_cal = V.intake_ledger, V.calibration_ledger

    def opener(file, mode="r", *a, **k):
        if isinstance(file, (str, bytes, os.PathLike)) and "r" in mode:
            sp.opens.append(_norm(os.fsdecode(file)))
        return real_open(file, mode, *a, **k)

    def src(rel, *a):
        if rel != V.OWN_SOURCE:
            sp.calls.append(("source", rel))
        return real_src(rel, *a)

    def shared(name, real):
        return lambda *a, **k: sp.shared.append(name) or real(*a, **k)
    monkeypatch.setattr(builtins, "open", opener)
    monkeypatch.setattr(io, "open", opener)
    monkeypatch.setattr(V, "source_sha256", src)
    monkeypatch.setattr(V, "intake_ledger", lambda *a, **k: sp.calls.append(("intake",)) or real_intake(*a, **k))
    monkeypatch.setattr(V, "calibration_ledger", lambda *a, **k: sp.calls.append(("calibration",)) or
                        real_cal(*a, **k))
    for owner, name in ((MI.IntakeState, "ledger"), (MI.IntakeState, "_read_result"), (MI.IntakeState, "reader"),
                        (MI.IntakeState, "read_series"), (CC.CalibrationState, "ledger"), (PC, "check_inputs"),
                        (PC, "load_rows")):
        monkeypatch.setattr(owner, name, shared(f"{getattr(owner, '__name__', owner)}.{name}", getattr(owner, name)))
    return sp


def holdout_csvs(intake):
    """Every HOLDOUT segment CSV in an intake state (read before the spy is reset)."""
    out, bdir = {}, os.path.join(intake, "batches")
    for b in os.listdir(bdir):
        res = json.load(builtins.open(os.path.join(bdir, b, "result.json"), encoding="utf-8"))
        if res["role"] == "HOLDOUT":
            out.update({_norm(os.path.join(bdir, b, x + ".csv")): x for x in res["segments"]})
    return out


def junction(link, target):
    """A Windows directory junction (a reparse point; no privilege needed), or skip where unavailable."""
    if os.name != "nt":
        pytest.skip("directory junctions are Windows-only")
    r = subprocess.run(["cmd", "/c", "mklink", "/J", link, target], capture_output=True, text=True)
    if r.returncode != 0 or not MI._is_link(link):
        pytest.skip("this account cannot create directory junctions")


def sentinel_dir(e):
    """A folder beside the access state that a traversal would reach, holding plausible files."""
    d = os.path.join(str(e["tmp"]), "outside")
    os.makedirs(d, exist_ok=True)
    for name in ("registration.json", "evaluation.json", "sentinel.json", "lock.json", "x.json"):
        with builtins.open(os.path.join(d, name), "wb") as f:
            f.write(b'{"sentinel": true}')
    return d


def rewrite(state, edit):
    """Rewrite the access journal with ``edit(events)`` and re-chain it, so every line is consistent again."""
    path = os.path.join(state, "journal.jsonl")
    events = [json.loads(x) for x in open(path, encoding="utf-8").read().splitlines()]
    prev, lines = GENESIS, []
    for ev in edit(events):
        ev = {k: v for k, v in ev.items() if k != "prev_sha256"}
        ev["prev_sha256"] = prev
        line = canonical(ev)
        lines.append(line)
        prev = digest_line(line)
    open(path, "wb").write(("\n".join(lines) + "\n").encode("utf-8"))


def forge_file(e, name, change):
    """Change one evaluation file and re-pin its hash in a re-chained journal (a consistent forgery)."""
    path = os.path.join(e["access"], "evaluations", e["A"], name)
    rec = json.load(open(path, encoding="utf-8"))
    change(rec)
    data = MI._json_bytes(rec)
    open(path, "wb").write(data)

    def edit(events):
        for ev in events:
            if ev["event"] == "EVALUATED":
                ev["files"][name] = hashlib.sha256(data).hexdigest()
        return events
    rewrite(e["access"], edit)


# ======================================================================== verified, with recalculation
def test_a_two_phase_evaluation_verifies_with_independent_recalculation(done):
    trees = (tree(done["access"]), tree(done["intake"]), tree(done["cal"]))
    out = verify(done)
    assert out["status"] == "VERIFIED" and out["exit_code"] == 0, out["checks"]
    assert out["independently_recalculated"] is True and out["writes"] == "none (read-only)"
    ev = A.AccessState(done["access"]).ledger()["evaluations"][done["A"]]["files"]["evaluation.json"]
    assert out["recalculated_label"] == ev["label"]
    assert out["recalculated_secondary_met"] == {a: ev["secondary"][a]["met"] for a in ("narrow", "broad")}
    assert (tree(done["access"]), tree(done["intake"]), tree(done["cal"])) == trees, "the verifier writes nothing"


def test_every_check_says_whether_it_is_provenance_or_recalculation(done):
    out = verify(done)
    kinds = {k: v["kind"] for k, v in out["checks"].items()}
    assert kinds == V.KIND
    assert {k for k, v in kinds.items() if v == "provenance"} == {
        "state", "anchor", "lock", "sources", "registration", "approval", "holdout_access", "evaluation_record",
        "labels"}
    assert {k for k, v in kinds.items() if v == "recalculation"} >= {
        "screen", "void_data", "holdout_bars", "arm_narrow", "arm_broad", "primary", "secondary", "diagnostics"}
    assert out["real_verification_gap"]["status"] == "documented for review; not implemented"
    assert out["not_recalculated"]


def test_the_recalculation_really_recomputes_the_numbers(done, monkeypatch):
    calls = []
    real = V.PV.recompute_arm
    monkeypatch.setattr(V.PV, "recompute_arm", lambda *a, **k: calls.append(a[3]) or real(*a, **k))
    assert verify(done)["status"] == "VERIFIED" and calls == ["narrow", "broad"]
    # nudge one served holdout close by one part in a million: every recalculated number moves
    monkeypatch.setattr(V.PV, "recompute_arm", real)
    orig = V.read_segments

    def nudged(intake, role, syms, window, rec=None, **k):
        rows, fps = orig(intake, role, syms, window, rec, **k)
        if role == MI.HOLDOUT:
            s = sorted(rows)[0]
            rows[s][5] = dict(rows[s][5], close=rows[s][5]["close"] * 1.000001)
        return rows, fps
    monkeypatch.setattr(V, "read_segments", nudged)
    out = verify(done)
    assert out["status"] == "REJECTED_MISMATCH" and {"arm_broad"} <= set(failed(out))


def test_the_verifier_never_asks_the_intake_for_the_holdout(done, monkeypatch):
    asked = []
    real = MI.IntakeState.reader
    monkeypatch.setattr(MI.IntakeState, "reader", lambda self, *a, **k: asked.append((a, k)) or real(self, *a, **k))
    assert verify(done)["status"] == "VERIFIED"
    assert asked == [], "no intake reader at all, so no holdout grant is used"


# ======================================================================== the anchor, sources, inputs
@pytest.mark.parametrize("anchor", ["0" * 64, "anchorB"])
def test_a_wrong_external_anchor_is_rejected_and_stops(done, anchor, spy):
    out = verify(done, anchor=done["anchorB"] if anchor == "anchorB" else anchor)
    assert out["status"] == "REJECTED_MISMATCH" and failed(out) == ["anchor"]
    assert out["stopped_before_dependent_reads"] is True
    assert spy.dependent() == [], "no source, calibration or intake read after a wrong anchor"
    assert spy.outside(done["access"]) == []


@pytest.mark.parametrize("anchor", [None, "", "A" * 64, "0" * 63, "0" * 65, " " + "0" * 63, "..\\" + "0" * 61])
def test_a_missing_or_malformed_external_anchor_is_refused_before_anything_is_read(done, anchor, spy):
    out = verify(done, anchor=anchor)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "ANCHOR_REQUIRED"
    assert spy.dependent() == [] and spy.outside(None) == [], "only the verifier's own source is read"


def test_an_anchor_that_does_not_derive_from_the_lock_is_rejected(done):
    d = os.path.join(done["access"], "locks", done["A"])
    text = open(os.path.join(d, A.ANCHOR_NAME), "rb").read().replace(b"label: ", b"label:  ")
    open(os.path.join(d, A.ANCHOR_NAME), "wb").write(text)
    new = hashlib.sha256(text).hexdigest()

    def edit(events):
        for ev in events:
            if ev["event"] == "LOCKED":
                ev["anchor_sha256"] = new
        return events
    rewrite(done["access"], edit)
    out = verify(done, anchor=new)
    assert "anchor" in failed(out)


def test_a_stale_method_source_is_rejected(done, monkeypatch):
    real = V.source_sha256
    monkeypatch.setattr(V, "source_sha256", lambda rel, *a: "0" * 64 if rel == "core/paper_wire.py" else real(rel, *a))
    out = verify(done)
    assert failed(out) == ["holdout_bars", "sources"]
    assert "core/paper_wire.py" in out["checks"]["sources"]["problems"][0]
    assert "sources" in out["checks"]["holdout_bars"]["problems"][0], "a stale method also keeps the holdout unread"


def test_inputs_changed_after_the_evaluation_are_rejected(done):
    imp(str(done["tmp"] / "late"), done["intake"], "WARMUP",
        {"ZZGONEUSDT": [date(2027, 4, 26) + timedelta(days=i) for i in range(5)]},
        datetime(2027, 6, 21, tzinfo=UTC), datetime(2027, 6, 21, 1, tzinfo=UTC))
    out = verify(done)
    assert "warmup" in failed(out) and out["independently_recalculated"] is False


# ======================================================================== altered, unapproved, replayed evidence
@pytest.mark.parametrize("target", ["evaluation.json", "narrow.json", "journal", "lock.json", "approval"])
def test_altered_evidence_is_refused(done, target):
    d = done["access"]
    path = {"evaluation.json": os.path.join(d, "evaluations", done["A"], "evaluation.json"),
            "narrow.json": os.path.join(d, "evaluations", done["A"], "narrow.json"),
            "lock.json": os.path.join(d, "locks", done["A"], "lock.json"),
            "approval": os.path.join(d, "approvals", done["A"], A.APPROVAL_NAME),
            "journal": os.path.join(d, "journal.jsonl")}[target]
    data = open(path, "rb").read()
    open(path, "wb").write(data.replace(b"FIXTURE", b"FIXTURX", 1) if target == "journal" else data + b" ")
    out = verify(done)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "STATE_INTEGRITY"


def test_a_consistent_forgery_of_an_arm_is_caught_by_recalculation(done):
    def change(rec):
        rec["series"]["net"][3] += 0.01
        rec["metrics"]["mean_net"] = float(np.mean(rec["series"]["net"]))
    forge_file(done, "broad.json", change)
    out = verify(done)
    assert out["status"] == "REJECTED_MISMATCH" and "arm_broad" in failed(out)


@pytest.mark.parametrize("change,check", [
    (lambda r: r.update(label="FIXTURE_BROAD_BETTER") or r["primary"].update(label="FIXTURE_BROAD_BETTER"),
     "primary"),
    (lambda r: r["primary"]["paired"].update(p_two_sided=0.001), "primary"),
    (lambda r: r["secondary"]["broad"].update(met=True, reasons=["all secondary checks met"]), "secondary"),
    (lambda r: r["secondary"]["narrow"]["dsr"].update(dsr=0.99), "secondary"),
    (lambda r: r["dsr_population"].update(n_trials=3), "secondary"),
    (lambda r: r["diagnostics"]["independent_positions"]["broad"].update(mean=7.5), "diagnostics"),
    (lambda r: r["holdout"].update(missing_days={}), "void_data"),
    (lambda r: r["window"].update(last_open_ms=0), "window"),
    (lambda r: r.update(confirmatory_eligible=True), "labels"),
    (lambda r: r.update(approval_sha256="1" * 64), "evaluation_record"),
])
def test_inconsistent_results_are_rejected(done, change, check):
    forge_file(done, "evaluation.json", change)
    out = verify(done)
    assert out["status"] == "REJECTED_MISMATCH" and check in failed(out), out["failed_checks"]


def test_an_unapproved_evaluation_is_rejected(done):
    rewrite(done["access"], lambda evs: [e for e in evs if e["event"] != "APPROVED"])
    out = verify(done)
    assert "approval" in failed(out) and any("unapproved" in p for p in out["checks"]["approval"]["problems"])


def test_a_replayed_evaluation_is_rejected(done):
    rewrite(done["access"], lambda evs: evs + [e for e in evs if e["event"] == "EVALUATED"])
    out = verify(done)
    assert "evaluation_record" in failed(out)
    assert any("no replay" in p for p in out["checks"]["evaluation_record"]["problems"])


def test_an_evaluation_shown_with_an_unopened_or_foreign_holdout_is_rejected(done, world, tmp_path):
    unopened = copy_state(world["intake2"], str(tmp_path / "unopened"))
    out = verify(done, intake=unopened)
    assert "holdout_access" in failed(out) and out["independently_recalculated"] is False
    # the same holdout opened for plan B in another state: the access record names another plan
    accb = copy_state(world["accessB0"], str(tmp_path / "accb"))
    foreign = copy_state(world["intake2"], str(tmp_path / "foreign"))
    rb = A.register(world["B"], world["anchorB"], foreign, world["cal"], accb, now=datetime(2027, 5, 4, 1, tzinfo=UTC))
    A.approve(write_approval(str(tmp_path / "apb"), approval(world["B"], rb["registration_sha256"], world["anchorB"])),
              accb, now=datetime(2027, 5, 5, tzinfo=UTC))
    assert A.evaluate(world["B"], world["anchorB"], foreign, world["cal"], accb, now=T_EVAL)["status"] == "EVALUATED"
    out = verify(done, intake=foreign)
    assert "holdout_access" in failed(out)


def test_an_evaluation_copied_into_a_state_with_two_plans_is_rejected(done, world):
    acc_b = os.path.join(world["accessB0"], "journal.jsonl")
    extra = [json.loads(x) for x in open(acc_b, encoding="utf-8").read().splitlines()]
    shutil.copytree(os.path.join(world["accessB0"], "locks", world["B"]),
                    os.path.join(done["access"], "locks", world["B"]))
    rewrite(done["access"], lambda evs: evs + [e for e in extra if e["event"] == "LOCKED"])
    out = verify(done)
    assert "state" in failed(out)


# ======================================================================== VOID_DATA and the fixture-only holdout read
def test_a_void_evaluation_verifies_without_any_holdout_read(world, tmp_path, monkeypatch):
    members = world["arms"]["broad"]["symbols"]
    i = copy_state(world["intake1"], str(tmp_path / "intake"))
    imp(str(tmp_path / "hold"), i, "HOLDOUT", {s: [d for d in HOLD if s not in members[:4] or d <= date(2027, 5, 19)]
                                               for s in NORMAL}, datetime(2027, 6, 20, tzinfo=UTC), T_HOLD)
    acc = copy_state(world["accessA1"], str(tmp_path / "acc"))
    assert A.evaluate(world["A"], world["anchorA"], i, world["cal"], acc, now=T_EVAL)["status"] == "VOID_DATA"
    roles = []
    real = V.read_segments
    monkeypatch.setattr(V, "read_segments", lambda intake, role, *a, **k: roles.append(role) or
                        real(intake, role, *a, **k))
    hold = holdout_csvs(i)
    sp = Spy()
    real_open = builtins.open

    def opener(file, mode="r", *a, **k):
        if isinstance(file, (str, bytes, os.PathLike)) and "r" in mode:
            sp.opens.append(_norm(os.fsdecode(file)))
        return real_open(file, mode, *a, **k)
    monkeypatch.setattr(builtins, "open", opener)
    monkeypatch.setattr(io, "open", opener)
    out = V.verify(world["A"], i, world["cal"], acc, world["anchorA"], now=T_EVAL)
    assert out["status"] == "VERIFIED", out["checks"]
    assert out["recalculated_void_data"][0]["date"] == "2027-05-20" and roles == ["WARMUP"]
    assert hold and not set(sp.opens) & set(hold), "a VOID_DATA verification opens no HOLDOUT CSV"


@pytest.mark.parametrize("rec", [None, {"mode": "REAL", "symbols": {"ZZAUSDT": "a" * 64}},
                                 {"mode": "FIXTURE", "symbols": {"BTCUSDT": "a" * 64}},
                                 {"mode": "FIXTURE", "symbols": {"ZZBUSDT": "a" * 64}}])
def test_holdout_segments_are_read_only_for_an_opened_fixture_record(done, rec, monkeypatch):
    reads = []
    monkeypatch.setattr(MI, "_read_regular", lambda *a, **k: reads.append(a) or b"")
    sym = "BTCUSDT" if rec and "BTCUSDT" in rec["symbols"] else "ZZAUSDT"
    with pytest.raises(V.Unavailable) as e:
        V.read_segments(done["intake"], MI.HOLDOUT, [sym], (date(2027, 5, 1), date(2027, 6, 9)), rec)
    assert "INDEPENDENT_REAL_RECALCULATION_UNAVAILABLE" in str(e.value) and reads == []


def test_an_unavailable_recalculation_is_never_reported_as_verified(done, monkeypatch):
    real = V.read_segments

    def no_holdout(intake, role, *a, **k):
        if role == MI.HOLDOUT:
            raise V.Unavailable("INDEPENDENT_REAL_RECALCULATION_UNAVAILABLE: test")
        return real(intake, role, *a, **k)
    monkeypatch.setattr(V, "read_segments", no_holdout)
    out = verify(done)
    assert out["status"] == "REJECTED_MISMATCH" and failed(out) == ["holdout_bars"]
    assert out["independently_recalculated"] is False


def test_real_flags_stay_off_and_the_gap_is_documented():
    assert A.REAL_ACCESS_ENABLED is False and MI.REAL_HOLDOUT_SERVING is False
    assert PC.REAL_CONFIRMATORY_ACCESS is False
    assert V.GATE_DEFAULTS == A.GATE_DEFAULTS and V.APPROVAL_STATEMENT == A.APPROVAL_STATEMENT
    assert len(V.REAL_GAP["safe_design_for_review"]) >= 4


# ======================================================================== path safety (P5A correction)
BAD_IDS = ["../outside", "..\\..\\outside", "C:\\outside", "C:/outside", "\\\\?\\C:\\outside",
           "\\\\server\\share\\x", "x:stream", "A" * 64, "a" * 63, "0" * 64 + "/..", "con", None, 7]


@pytest.mark.parametrize("bad", BAD_IDS)
def test_journal_plan_ids_must_be_canonical_before_any_path_is_built(done, spy, bad):
    sentinel_dir(done)

    def edit(events):
        for ev in events:
            if ev["event"] == "REGISTERED":
                ev["plan_sha256"] = bad
        return events
    rewrite(done["access"], edit)
    spy.reset()
    out = verify(done)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "EVIDENCE_MALFORMED", out
    assert spy.outside(done["access"]) == [] and spy.dependent() == []
    assert spy.artifacts(done["access"]) == [], "every id is checked before the first artifact is read"


@pytest.mark.parametrize("bad", ["../outside/x", "..\\outside\\x", "C:\\outside\\x", "0" * 63, None])
def test_journal_rejection_ids_must_be_canonical(done, spy, bad):
    sentinel_dir(done)
    rewrite(done["access"], lambda evs: evs + [{"event": "REJECTED", "time": "2027-06-20T12:00:00+00:00",
                                                "command": "x", "codes": [], "input_sha256": None,
                                                "rejection_sha256": bad}])
    spy.reset()
    out = verify(done)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "EVIDENCE_MALFORMED"
    assert spy.outside(done["access"]) == [] and spy.artifacts(done["access"]) == []


@pytest.mark.parametrize("files,status", [
    (lambda f: {**f, "../outside/sentinel.json": "0" * 64}, "EVALUATED"),
    (lambda f: {**f, "..\\outside\\sentinel.json": "0" * 64}, "EVALUATED"),
    (lambda f: {**f, "C:\\outside\\sentinel.json": "0" * 64}, "EVALUATED"),
    (lambda f: {**f, "extra.json": "0" * 64}, "EVALUATED"),
    (lambda f: {k: v for k, v in f.items() if k != "narrow.json"}, "EVALUATED"),
    (lambda f: f, "VOID_DATA"),
    (lambda f: {"evaluation.json": f["evaluation.json"]}, "EVALUATED"),
    (lambda f: f, "PASSED"),
    (lambda f: {**f, "evaluation.json": "../../outside"}, "EVALUATED"),
    (lambda f: ["evaluation.json"], "EVALUATED"),
])
def test_evaluation_artifacts_must_be_exactly_the_allowed_set(done, spy, files, status):
    sentinel_dir(done)

    def edit(events):
        for ev in events:
            if ev["event"] == "EVALUATED":
                ev["files"], ev["status"] = files(ev["files"]), status
        return events
    rewrite(done["access"], edit)
    spy.reset()
    out = verify(done)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "EVIDENCE_MALFORMED"
    assert spy.outside(done["access"]) == [] and spy.artifacts(done["access"]) == []


@pytest.mark.parametrize("change", [
    lambda src: src.update({"../outside/sentinel.json": "0" * 64}),
    lambda src: src.update({"..\\outside\\sentinel.json": "0" * 64}),
    lambda src: src.update({"C:\\Windows\\win.ini": "0" * 64}),
    lambda src: src.update({"core/../../outside/sentinel.json": "0" * 64}),
    lambda src: src.update({"core/paper_access_verify.py": "0" * 64}),
    lambda src: src.pop("core/paper_wire.py"),
    lambda src: src.update({"core/paper_wire.py": "../x"}),
])
def test_the_lock_must_pin_exactly_the_known_sources_before_any_is_read(done, spy, change):
    sentinel_dir(done)
    path = os.path.join(done["access"], "locks", done["A"], "lock.json")
    rec = json.load(builtins.open(path, encoding="utf-8"))
    change(rec["source_sha256"])
    data = MI._json_bytes(rec)
    with builtins.open(path, "wb") as f:
        f.write(data)

    def edit(events):
        for ev in events:
            if ev["event"] == "LOCKED":
                ev["lock_sha256"] = hashlib.sha256(data).hexdigest()
        return events
    rewrite(done["access"], edit)
    spy.reset()
    out = verify(done)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "EVIDENCE_MALFORMED"
    assert spy.dependent() == [] and spy.outside(done["access"]) == []


@pytest.mark.parametrize("change", [
    lambda r: r["holdout"]["fingerprints"].update({"../outside": "0" * 64}),
    lambda r: r["holdout"]["fingerprints"].update({"C:\\outside": "0" * 64}),
    lambda r: r["holdout"].update(fingerprints={"ZZAUSDT": "../x"}),
])
def test_malformed_evaluation_contents_are_refused_before_dependent_reads(done, spy, change):
    forge_file(done, "evaluation.json", change)
    spy.reset()
    out = verify(done)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "EVIDENCE_MALFORMED"
    assert spy.dependent() == [] and spy.outside(done["access"]) == []


def test_check_evidence_refuses_unsafe_pair_names_and_foreign_arms(done):
    led = A.AccessState(done["access"]).ledger()
    lk, reg = led["locks"][done["A"]], led["registrations"][done["A"]]["record"]
    ev = led["evaluations"][done["A"]]["files"]["evaluation.json"]
    V.check_evidence(lk["plan"], lk["lock"], reg, ev)                      # the valid evidence passes
    for bad in ("..\\ZZAUSDT", "../ZZAUSDT", "C:ZZAUSDT", "zzausdt", "ZZA USDT"):
        plan = json.loads(json.dumps(lk["plan"]))
        plan["candidates"]["symbols"][bad] = "0" * 64
        plan["candidates"]["clusters"][bad] = 0
        with pytest.raises(MI.Refusal) as e:
            V.check_evidence(plan, lk["lock"], reg, ev)
        assert e.value.code == "EVIDENCE_MALFORMED"
    reg2 = json.loads(json.dumps(reg))
    reg2["arms"]["broad"]["symbols"].append("ZZOTHERUSDT")
    with pytest.raises(MI.Refusal):
        V.check_evidence(lk["plan"], lk["lock"], reg2, ev)
    with pytest.raises(MI.Refusal):
        V.check_evidence(lk["plan"], {k: v for k, v in lk["lock"].items() if k != "intake"}, reg, ev)


def test_the_plan_argument_must_be_canonical(done, spy):
    for bad in ("..\\" + done["A"][:60], done["A"].upper(), "C:/x", ""):
        spy.reset()
        out = V.verify(bad, done["intake"], done["cal"], done["access"], done["anchorA"], now=T_EVAL)
        assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "EVIDENCE_MALFORMED"
        assert spy.outside(None) == [] and spy.dependent() == []


def test_a_junctioned_artifact_folder_is_refused_before_it_is_entered(done, spy):
    d = os.path.join(done["access"], "evaluations", done["A"])
    outside = os.path.join(str(done["tmp"]), "outside_eval")
    shutil.move(d, outside)
    junction(d, outside)
    try:
        spy.reset()
        out = verify(done)
        assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "UNSAFE_PATH"
        assert spy.under(d) == [] and spy.under(outside) == [] and spy.dependent() == []
    finally:
        os.rmdir(d)                                       # removes the junction only


def test_a_junctioned_access_root_is_refused_before_the_journal_is_read(done, spy):
    link = os.path.join(str(done["tmp"]), "access_link")
    junction(link, done["access"])
    try:
        spy.reset()
        out = V.verify(done["A"], done["intake"], done["cal"], link, done["anchorA"], now=T_EVAL)
        assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "UNSAFE_PATH"
        assert spy.under(link) == [] and spy.under(done["access"]) == []
    finally:
        os.rmdir(link)


def test_a_junction_inside_the_intake_is_refused_before_any_intake_code_reads_it(done, spy):
    bdir = os.path.join(done["intake"], "batches")
    victim = sorted(os.listdir(bdir))[0]
    d = os.path.join(bdir, victim)
    outside = os.path.join(str(done["tmp"]), "outside_batch")
    shutil.move(d, outside)
    junction(d, outside)
    try:
        spy.reset()
        out = verify(done)
        assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "UNSAFE_PATH"
        assert spy.under(d) == [] and spy.under(outside) == []
        assert spy.shared == [] and ("calibration",) not in spy.dependent()
    finally:
        os.rmdir(d)


def test_a_junction_inside_the_calibration_state_is_refused_before_it_is_read(done, spy, world):
    cal = copy_state(world["cal"], str(done["tmp"] / "cal"))
    rdir = os.path.join(cal, "runs")
    victim = sorted(os.listdir(rdir))[0]
    d = os.path.join(rdir, victim)
    outside = os.path.join(str(done["tmp"]), "outside_cal")
    shutil.move(d, outside)
    junction(d, outside)
    try:
        spy.reset()
        out = V.verify(done["A"], done["intake"], cal, done["access"], done["anchorA"], now=T_EVAL)
        assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "UNSAFE_PATH"
        assert spy.under(d) == [] and spy.under(outside) == [] and spy.shared == []
    finally:
        os.rmdir(d)


def test_a_symlinked_artifact_is_refused_where_symlinks_are_available(done, spy):
    sentinel = os.path.join(sentinel_dir(done), "sentinel.json")
    leaf = os.path.join(done["access"], "approvals", done["A"], A.APPROVAL_NAME)
    os.replace(leaf, leaf + ".moved")
    try:
        os.symlink(sentinel, leaf)
    except (OSError, NotImplementedError):
        os.replace(leaf + ".moved", leaf)
        pytest.skip("this account cannot create symbolic links")
    spy.reset()
    out = verify(done)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "UNSAFE_PATH"
    assert _norm(sentinel) not in spy.opens


def test_an_artifact_reporting_a_reparse_point_is_refused_unread(done, spy, monkeypatch):
    """A mock of the Windows reparse attribute on one leaf file (this account cannot create file symlinks)."""
    leaf = _norm(os.path.join(done["access"], "approvals", done["A"], A.APPROVAL_NAME))
    real = MI._is_link
    monkeypatch.setattr(MI, "_is_link", lambda path: _norm(path) == leaf or real(path))
    spy.reset()
    out = verify(done)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "UNSAFE_PATH"
    assert leaf not in spy.opens and spy.dependent() == []


@pytest.mark.parametrize("parts", [[], [".."], ["..", "x"], ["a\\b"], ["a/b"], ["C:"], ["C:x"], ["con.json"],
                                   ["NUL"], ["com1"], ["x."], ["x.json:stream"], ["x y"], [" x"], [""],
                                   ["\\\\?\\C:\\x"], [None]])
def test_safe_read_refuses_unsafe_components_without_touching_the_disk(tmp_path, spy, parts):
    spy.reset()
    with pytest.raises(MI.Refusal) as e:
        V.safe_read(str(tmp_path), parts, 1000)
    assert e.value.code == "UNSAFE_PATH" and spy.opens == []


def test_safe_read_is_bounded_regular_and_confined(tmp_path):
    root = str(tmp_path)
    os.makedirs(os.path.join(root, "d"))
    with builtins.open(os.path.join(root, "d", "f.json"), "wb") as f:
        f.write(b"x" * 10)
    assert V.safe_read(root, ["d", "f.json"], 10) == b"x" * 10
    for parts, limit in ((["d", "f.json"], 9), (["d"], 100)):
        with pytest.raises(MI.Refusal) as e:
            V.safe_read(root, parts, limit)
        assert e.value.code == "UNSAFE_PATH"
    with pytest.raises(OSError):
        V.safe_read(root, ["d", "missing.json"], 10)
    with pytest.raises(OSError):
        V.safe_read(root, ["nope", "f.json"], 10)


@pytest.mark.parametrize("rel", ["../x.py", "core/../../x.py", "C:/x.py", "C:\\x.py", "core/paper_access_verify2.py",
                                 "core\\paper_wire.py", "", None])
def test_source_names_outside_the_known_set_are_refused_unread(spy, rel):
    with pytest.raises(MI.Refusal) as e:
        V.source_sha256(rel)
    assert e.value.code == "EVIDENCE_MALFORMED" and spy.opens == []


def test_segment_reads_take_pair_names_only(done, spy):
    for bad in ("../ZZAUSDT", "..\\ZZAUSDT", "C:\\x", "ZZAUSDT.csv"):
        spy.reset()
        with pytest.raises(MI.Refusal) as e:
            V.read_segments(done["intake"], MI.WARMUP, [bad], (date(2027, 1, 1), date(2027, 4, 30)))
        assert e.value.code == "EVIDENCE_MALFORMED" and spy.opens == [] and spy.dependent() == []


def test_the_known_source_set_is_exactly_the_lock_sources():
    assert V.pinned_source_set_ok(A.SOURCES) and len(set(A.SOURCES)) == V.PINNED_SOURCES_COUNT
    assert not V.pinned_source_set_ok(list(A.SOURCES)[:-1]) and not V.pinned_source_set_ok(
        list(A.SOURCES)[:-1] + ["core/paper_access_verify.py"])
    assert V.EVAL_FILES["VOID_DATA"] == {"evaluation.json"}
    with pytest.raises(MI.Refusal):                       # a known name without a validated lock set is refused
        V.source_sha256("core/paper_contract.py")


# ======================================================================== V3: own replays, HOLDOUT open boundary
def test_a_valid_fixture_verifies_without_any_shared_reader_and_opens_only_bound_holdout_csvs(done, spy):
    hold = holdout_csvs(done["intake"])
    members = set(done["arms"]["broad"]["symbols"])
    spy.reset()
    out = verify(done)
    assert out["status"] == "VERIFIED" and out["independently_recalculated"] is True
    assert spy.shared == [], "no shared intake, calibration or contract reader is called"
    opened = {x for x in spy.opens if x in hold}
    assert opened and {hold[x] for x in opened} == members, "exactly the bound arm's holdout segments"
    assert spy.outside_all(done["access"], done["intake"], done["cal"], APP) == []


def _rekey_access(e, change):
    """Rewrite the intake's holdout access record and re-pin it in a re-chained intake journal."""
    st = MI.IntakeState(e["intake"])
    old = MI.status(e["intake"], now=T_EVAL)["holdout_access"]["access_sha256"]
    rec = json.load(builtins.open(st.access_path(old), encoding="utf-8"))
    change(rec)
    data = MI._json_bytes(rec)
    new = hashlib.sha256(data).hexdigest()
    with builtins.open(st.access_path(new), "wb") as f:
        f.write(data)

    def edit(events):
        for ev in events:
            if ev["event"] == "HOLDOUT_OPENED":
                ev["access_sha256"] = new
        return events
    rewrite(e["intake"], edit)


@pytest.mark.parametrize("case", ["wrong_anchor", "unopened", "approval_removed", "replayed", "real_record",
                                  "window_widened", "foreign_plan_record", "stale_source", "warmup_changed"])
def test_refused_or_rejected_cases_open_no_holdout_csv(done, world, spy, case, monkeypatch):
    intake = done["intake"]
    if case == "unopened":
        intake = copy_state(world["intake2"], str(done["tmp"] / "unopened"))
    elif case == "approval_removed":
        rewrite(done["access"], lambda evs: [x for x in evs if x["event"] != "APPROVED"])
    elif case == "replayed":
        rewrite(done["access"], lambda evs: evs + [x for x in evs if x["event"] == "EVALUATED"])
    elif case == "real_record":
        _rekey_access(done, lambda r: r.update(mode="REAL"))
    elif case == "window_widened":
        _rekey_access(done, lambda r: r["window"].update(last="2027-06-19"))
    elif case == "foreign_plan_record":
        _rekey_access(done, lambda r: r.update(plan_sha256=done["B"]))
    elif case == "warmup_changed":
        imp(str(done["tmp"] / "late"), intake, "WARMUP",
            {"ZZGONEUSDT": [date(2027, 4, 26) + timedelta(days=i) for i in range(5)]},
            datetime(2027, 6, 21, tzinfo=UTC), datetime(2027, 6, 21, 1, tzinfo=UTC))
    elif case == "stale_source":
        real = V.source_sha256
        monkeypatch.setattr(V, "source_sha256", lambda rel, *a: "0" * 64 if rel == "core/paper_wire.py"
                            else real(rel, *a))
    hold = holdout_csvs(intake)
    spy.reset()
    out = V.verify(done["A"], intake, done["cal"], done["access"],
                   "0" * 64 if case == "wrong_anchor" else done["anchorA"], now=T_EVAL)
    assert out["status"] in ("REJECTED_MISMATCH", "REFUSED") and out.get("independently_recalculated") is not True
    assert hold and not set(spy.opens) & set(hold), f"{case}: a HOLDOUT CSV was opened"
    assert spy.shared == []


# ======================================================================== journal order (equal timestamps prove nothing)
def _journal_events(state):
    return [json.loads(x) for x in builtins.open(os.path.join(state, "journal.jsonl"), encoding="utf-8").read()
            .splitlines()]


def _line(evs, kind):
    return next(i for i, e in enumerate(evs) if e["event"] == kind)


def _swap(a, b):
    def edit(evs):
        i, j = _line(evs, a), _line(evs, b)
        evs[i], evs[j] = evs[j], evs[i]
        return evs
    return edit


def _evaluated_before_approved_at_one_time(evs):
    """EVALUATED recorded before APPROVED, and the APPROVED line given the evaluation's own timestamp, so that
    every time comparison in the verifier (each of them ``<=``) still holds."""
    i, j = _line(evs, "APPROVED"), _line(evs, "EVALUATED")
    evs[i]["time"] = evs[j]["time"]
    evs[i], evs[j] = evs[j], evs[i]
    return evs


ORDER_CASES = {
    "evaluated_before_approved_at_equal_time": _evaluated_before_approved_at_one_time,
    "evaluated_before_approved": _swap("APPROVED", "EVALUATED"),
    "approved_before_registered": _swap("REGISTERED", "APPROVED"),
    "registered_before_locked": _swap("LOCKED", "REGISTERED"),
    "evaluated_before_registered": _swap("REGISTERED", "EVALUATED"),
    "reversed": lambda evs: evs[::-1],
}


def test_replay_keeps_each_events_journal_line_and_a_valid_fixture_is_in_order(done):
    kinds = [e["event"] for e in _journal_events(done["access"])]
    ev = V.replay(done["access"])[done["A"]]
    seq = {k: [x["seq"] for x in ev[k]] for k in V.LIFECYCLE}
    assert seq == {k: [kinds.index(k) + 1] for k in V.LIFECYCLE}, "seq is the event's line in the hash chain"
    assert seq["LOCKED"] < seq["REGISTERED"] < seq["APPROVED"] < seq["EVALUATED"]
    assert V.LIFECYCLE == ("LOCKED", "REGISTERED", "APPROVED", "EVALUATED") and V.lifecycle_order(ev) == []
    out = verify(done)                                       # and the valid fixture verifies as before
    assert out["status"] == "VERIFIED" and out["exit_code"] == 0 and out["independently_recalculated"] is True
    assert out["failed_checks"] == [] and out["checks"]["state"] == {"kind": "provenance", "problems": []}


def test_the_lifecycle_order_is_judged_by_journal_line_only():
    def ev(**lines):
        return {k: [{"seq": n} for n in (v if isinstance(v, list) else [v])] for k, v in lines.items()}
    assert V.lifecycle_order(ev(LOCKED=1, REGISTERED=2, APPROVED=3, EVALUATED=4)) == []
    assert V.lifecycle_order(ev(LOCKED=1, REGISTERED=5, APPROVED=9, EVALUATED=40)) == []    # other lines in between
    assert V.lifecycle_order(ev(LOCKED=1, REGISTERED=2, EVALUATED=3)) == []    # a missing approval is another check
    assert V.lifecycle_order(ev(LOCKED=1)) == [] and V.lifecycle_order({}) == []
    for bad in (ev(LOCKED=1, REGISTERED=2, APPROVED=4, EVALUATED=3), ev(LOCKED=2, REGISTERED=1, APPROVED=3, EVALUATED=4),
                ev(LOCKED=1, REGISTERED=3, APPROVED=2, EVALUATED=4), ev(LOCKED=4, REGISTERED=3, APPROVED=2, EVALUATED=1),
                ev(LOCKED=1, REGISTERED=2, EVALUATED=[3, 5], APPROVED=4),      # one evaluation ahead of the approval
                ev(LOCKED=[1, 5], REGISTERED=2, APPROVED=3, EVALUATED=4),      # a second lock after the registration
                ev(LOCKED=2, EVALUATED=1)):
        got = V.lifecycle_order(bad)
        assert len(got) == 1 and "out of order" in got[0] and "whatever their timestamps" in got[0]
    assert "EVALUATED at line 3" in V.lifecycle_order(ev(LOCKED=1, REGISTERED=2, APPROVED=4, EVALUATED=3))[0]


@pytest.mark.parametrize("case", sorted(ORDER_CASES))
def test_a_rechained_journal_with_events_out_of_order_is_rejected_before_any_holdout_open(done, spy, case):
    """The journal is rewritten with the plan's events in another order and re-chained, so its hash chain and every
    artifact hash are valid. With equal timestamps no time comparison can tell; the journal sequence does."""
    rewrite(done["access"], ORDER_CASES[case])
    evs = _journal_events(done["access"])
    assert V._chain(builtins.open(os.path.join(done["access"], "journal.jsonl"), "rb").read()) == evs   # a valid chain
    hold = holdout_csvs(done["intake"])
    spy.reset()
    out = verify(done)
    assert out["status"] == "REJECTED_MISMATCH" and out["exit_code"] == 2
    assert out["independently_recalculated"] is False and out["recalculated_label"] is None
    assert "state" in failed(out) and out["checks"]["state"]["kind"] == "provenance"
    assert any("out of order" in p and "whatever their timestamps" in p for p in out["checks"]["state"]["problems"])
    assert out["checks"]["holdout_bars"]["problems"] == []          # never reached: the run stopped at the state check
    assert hold and not set(spy.opens) & set(hold), f"{case}: a HOLDOUT CSV was opened"
    # no intake segment CSV of any role (WARMUP or HOLDOUT): the calibration state's own run outputs (for example
    # calibration_table.csv) are re-hashed by its ledger replay before the state check stops, and are not segments
    segments = [x for x in spy.under(os.path.join(done["intake"], "batches")) if x.endswith(".csv")]
    assert not segments, f"{case}: an intake segment CSV was opened ({segments[:3]})"
    assert spy.shared == []
    if case == "evaluated_before_approved_at_equal_time":
        i, j = _line(evs, "EVALUATED"), _line(evs, "APPROVED")
        assert i < j and evs[i]["time"] == evs[j]["time"]
        assert failed(out) == ["state"], "every timestamp check still holds: only the journal sequence gives it away"


def test_a_later_holdout_batch_past_the_window_is_rejected_on_metadata_before_any_holdout_open(done, spy):
    """A later synthetic HOLDOUT batch for a bound pair, after the evaluated dates: the series fingerprint changes
    but the in-window coverage does not, so the pin must be compared on the replayed metadata before any CSV opens."""
    pair = sorted(done["arms"]["broad"]["symbols"])[0]
    pins = V.intake_ledger(done["intake"])["holdout_access"]["record"]["symbols"]
    spans = lambda: V.series_spans(V.intake_ledger(done["intake"]), MI.HOLDOUT, [pair])  # noqa: E731
    before, cover = V.intake_ledger(done["intake"])["series"][(MI.HOLDOUT, pair)], spans()
    imp(str(done["tmp"] / "later"), done["intake"], "HOLDOUT", {pair: [date(2027, 6, 20)]},   # the walk's last day
        datetime(2027, 6, 21, tzinfo=UTC), datetime(2027, 6, 21, 1, tzinfo=UTC))
    after = V.intake_ledger(done["intake"])["series"][(MI.HOLDOUT, pair)]
    assert before["fingerprint"] == pins[pair] != after["fingerprint"], "the metadata fingerprint changes"
    window = (V.HOLDOUT_FIRST, date(2027, 6, 9))                     # the evaluated holdout days (40 bars)
    assert (before["first"], before["last"]) == (after["first"], "2027-06-19") and after["last"] == "2027-06-20"
    assert V.missing_days(spans(), *window) == V.missing_days(cover, *window), "in-window coverage is unchanged"
    hold = holdout_csvs(done["intake"])
    spy.reset()
    out = verify(done)
    assert out["status"] == "REJECTED_MISMATCH" and out.get("independently_recalculated") is not True
    assert set(failed(out)) == {"holdout_access", "holdout_bars"}, failed(out)
    assert any(pair in x and "pin" in x for x in out["checks"]["holdout_access"]["problems"]), out["checks"]
    assert hold and not set(spy.opens) & set(hold), "a HOLDOUT CSV was opened before the pin was compared"
    assert spy.shared == []


INTAKE_BAD = ["../outside", "..\\outside", "C:\\outside", "\\\\?\\C:\\outside", "x:stream", "A" * 64]


@pytest.mark.parametrize("field", ["batch_sha256", "result_sha256", "calibration_sha256", "evidence",
                                   "access_sha256", "rejection_sha256"])
@pytest.mark.parametrize("bad", INTAKE_BAD)
def test_forged_intake_journal_ids_are_refused_before_any_artifact_or_holdout_read(done, spy, field, bad):
    sentinel_dir(done)
    hold = holdout_csvs(done["intake"])

    def edit(events):
        if field == "rejection_sha256":
            return events + [{"event": "BATCH_REJECTED", "time": "2027-06-20T12:00:00.000000+00:00",
                              "policy_sha256": MI.policy_sha256(), "rejection_sha256": bad, "input_sha256": None,
                              "codes": []}]
        kind = {"batch_sha256": "BATCH_ACCEPTED", "result_sha256": "BATCH_ACCEPTED",
                "calibration_sha256": "CALIBRATION_PINNED", "evidence": "CALIBRATION_PINNED",
                "access_sha256": "HOLDOUT_OPENED"}[field]
        for ev in events:
            if ev["event"] == kind:
                ev[field] = [bad] if field == "evidence" else bad
                break
        return events
    rewrite(done["intake"], edit)
    spy.reset()
    out = verify(done)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "EVIDENCE_MALFORMED", out
    assert spy.shared == [] and not set(spy.opens) & set(hold)
    assert spy.outside_all(done["access"], done["intake"], APP) == []
    assert [x for x in spy.under(done["intake"]) if not x.endswith("journal.jsonl")] == [], \
        "every intake id is checked before the first intake artifact is read"


def _forge_result(e, role, change):
    """Rewrite one batch result of ``role`` and re-pin it in a re-chained intake journal."""
    bdir = os.path.join(e["intake"], "batches")
    for b in sorted(os.listdir(bdir)):
        path = os.path.join(bdir, b, "result.json")
        res = json.load(builtins.open(path, encoding="utf-8"))
        if res["role"] == role:
            break
    change(res)
    data = MI._json_bytes(res)
    with builtins.open(path, "wb") as f:
        f.write(data)

    def edit(events):
        for ev in events:
            if ev["event"] == "BATCH_ACCEPTED" and ev["batch_sha256"] == b:
                ev["result_sha256"] = hashlib.sha256(data).hexdigest()
        return events
    rewrite(e["intake"], edit)


def _first(d):
    return sorted(d)[0]


@pytest.mark.parametrize("role", ["HOLDOUT", "WARMUP"])
@pytest.mark.parametrize("change", [
    lambda r: r["segments"].update({"../outside": r["segments"][_first(r["segments"])]}),
    lambda r: r["segments"].update({"C:\\outside": r["segments"][_first(r["segments"])]}),
    lambda r: r["segments"][_first(r["segments"])].update(csv_sha256="..\\..\\outside"),
    lambda r: r["segments"][_first(r["segments"])].update(rows="7"),
    lambda r: r["segments"][_first(r["segments"])].update(first_date="../x"),
    lambda r: r["files"][0].update(archive_sha256="C:\\outside\\x.zip"),
    lambda r: r["files"][0].update(checksum_sha256="../outside"),
    lambda r: r["files"][0].update(symbol="../outside"),
    lambda r: r.update(role="CONSUMED"),
])
def test_forged_nested_intake_records_are_refused_before_any_holdout_read(done, spy, role, change):
    sentinel_dir(done)
    hold = holdout_csvs(done["intake"])
    _forge_result(done, role, change)
    spy.reset()
    out = verify(done)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "EVIDENCE_MALFORMED", out
    assert spy.shared == [] and not set(spy.opens) & set(hold)
    assert spy.outside_all(done["access"], done["intake"], APP) == []


def _forge_cal(e, sub, change, field):
    """Rewrite a calibration registration or run report and re-pin it in a re-chained calibration journal."""
    cal = copy_state(e["cal"], str(e["tmp"] / "cal"))
    plan_id = e["cal_plan"]
    path = os.path.join(cal, sub, plan_id, "registration.json" if sub == "plans" else "report.json")
    rec = json.load(builtins.open(path, encoding="utf-8"))
    change(rec)
    data = MI._json_bytes(rec)
    with builtins.open(path, "wb") as f:
        f.write(data)

    def edit(events):
        for ev in events:
            if ev.get("plan_sha256") == plan_id and field in ev:
                ev[field] = hashlib.sha256(data).hexdigest()
        return events
    rewrite(cal, edit)
    return cal


@pytest.mark.parametrize("sub,field,change", [
    ("plans", "registration_sha256", lambda r: r["fee_evidence"].update(path="../outside/fee.txt")),
    ("plans", "registration_sha256", lambda r: r["fee_evidence"].update(path="..\\outside\\fee.txt")),
    ("plans", "registration_sha256", lambda r: r["fee_evidence"].update(path="C:\\outside\\fee.txt")),
    ("plans", "registration_sha256", lambda r: r["fee_evidence"].update(path="C:/outside/fee.txt")),
    ("plans", "registration_sha256", lambda r: r["fee_evidence"].update(path="a/b/c/d/e/f.txt")),
    ("plans", "registration_sha256", lambda r: r["fee_evidence"].update(sha256="../x")),
    ("runs", "report_sha256", lambda r: r["outputs"].update({"../../outside/x.json": "0" * 64})),
    ("runs", "report_sha256", lambda r: r["outputs"].update({"calibration/..\\..\\x": "0" * 64})),
    ("runs", "report_sha256", lambda r: r["outputs"].update({"C:/outside/x.json": "0" * 64})),
    ("runs", "report_sha256", lambda r: r["outputs"].update({"calibration/extra.json": "0" * 64})),
    ("runs", "report_sha256", lambda r: r["outputs"].pop("calibration/COST_CALIBRATION.json")),
])
def test_forged_calibration_records_are_refused_before_their_paths_are_used(done, spy, sub, field, change):
    sentinel_dir(done)
    cal = _forge_cal(done, sub, change, field)
    hold = holdout_csvs(done["intake"])
    spy.reset()
    out = V.verify(done["A"], done["intake"], cal, done["access"], done["anchorA"], now=T_EVAL)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "EVIDENCE_MALFORMED", out
    assert spy.shared == [] and not set(spy.opens) & set(hold)
    assert spy.outside_all(done["access"], done["intake"], cal, APP) == []


@pytest.mark.parametrize("field,bad", [("plan_sha256", "../outside"), ("registration_sha256", "C:\\outside"),
                                       ("report_sha256", "..\\outside"), ("calibration_sha256", "0" * 63),
                                       ("rejection_sha256", "\\\\?\\C:\\outside")])
def test_forged_calibration_journal_ids_are_refused(done, spy, field, bad):
    sentinel_dir(done)
    cal = copy_state(done["cal"], str(done["tmp"] / "cal"))

    def edit(events):
        if field == "rejection_sha256":
            return events + [{"event": "REJECTED", "time": "2026-11-09T12:00:00.000000+00:00", "command": "run",
                              "rejection_sha256": bad, "input_sha256": None, "codes": []}]
        for ev in events:
            if field in ev:
                ev[field] = bad
                break
        return events
    rewrite(cal, edit)
    spy.reset()
    out = V.verify(done["A"], done["intake"], cal, done["access"], done["anchorA"], now=T_EVAL)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "EVIDENCE_MALFORMED", out
    assert spy.shared == [] and [x for x in spy.under(cal) if not x.endswith("journal.jsonl")] == []


def test_a_missing_raw_reference_is_refused_without_opening_it(done, spy):
    res_dir = os.path.join(done["intake"], "batches")
    b = sorted(os.listdir(res_dir))[0]
    res = json.load(builtins.open(os.path.join(res_dir, b, "result.json"), encoding="utf-8"))
    os.remove(os.path.join(done["intake"], "raw", res["files"][0]["archive_sha256"]))
    spy.reset()
    out = verify(done)
    assert out["status"] == "REFUSED" and out["problems"][0]["code"] == "STATE_INTEGRITY"
    batches = {_norm(os.path.join(done["intake"], "raw", x)) for x in os.listdir(res_dir)}
    raw_opens = [x for x in spy.opens if x.startswith(_norm(os.path.join(done["intake"], "raw")) + os.sep)]
    assert set(raw_opens) <= batches, "only batch manifest copies are opened under raw/, never an archive"


def test_the_verifier_code_calls_no_shared_state_reader():
    import ast
    tree_ = ast.parse(builtins.open(os.path.join(APP, "core", "paper_access_verify.py"), encoding="utf-8").read())
    attrs = {n.attr for n in ast.walk(tree_) if isinstance(n, ast.Attribute)}
    assert not attrs & {"IntakeState", "CalibrationState", "check_inputs", "load_rows", "_read_result", "ledger",
                        "reader", "read_series"}


# ======================================================================== command line and isolation
def _cli(*args):
    p = subprocess.run([sys.executable, "-m", "core.paper_access_verify", *args], cwd=APP, capture_output=True,
                       text=True, timeout=600, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    return p.returncode, json.loads(p.stdout)


def test_the_command_line_verifies_and_rejects(done):
    args = ["--state-dir", done["access"], "verify", "--plan", done["A"], "--intake-state", done["intake"],
            "--calibration-state", done["cal"]]
    code, out = _cli(*args, "--expect-anchor-sha256", done["anchorA"])
    assert code == 0 and out["status"] == "VERIFIED" and out["independently_recalculated"] is True
    code, out = _cli(*args, "--expect-anchor-sha256", "0" * 64)
    assert code == 2 and out["failed_checks"] == ["anchor"]


def test_the_verifier_loads_neither_the_two_phase_module_nor_the_evaluator_harness_or_stats():
    p = subprocess.run([sys.executable, "-c", "import json, sys; import core.paper_access_verify; "
                        "print(json.dumps(sorted(sys.modules)))"], cwd=APP, capture_output=True, text=True,
                       timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    loaded = json.loads(p.stdout)
    assert not [m for m in loaded if m.startswith(("core.paper_access", "core.paper_wire", "core.universe_comparison",
                                                   "core.stats", "core.trade_execution", "core.paper_trader",
                                                   "core.coinex_client", "core.history", "core.live_data",
                                                   "core.venues", "core.safety", "core.dev_estimate"))
                and m != "core.paper_access_verify"
                or m.split(".")[0] in ("requests", "urllib3", "ccxt", "websockets", "streamlit")]


def test_nothing_outside_the_tests_imports_the_verifier_and_it_grants_no_holdout():
    import re
    src = open(os.path.join(APP, "core", "paper_access_verify.py"), encoding="utf-8").read()
    assert not re.search(r"open_holdout|holdout_access\s*=", src)
    hits = []
    for d, dirs, files in os.walk(APP):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            if fn.endswith(".py") and fn != "paper_access_verify.py":
                s = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if re.search(r"^\s*(from\s+core\.paper_access_verify\b|import\s+core\.paper_access_verify\b|"
                             r"from\s+core\s+import[^\n]*\bpaper_access_verify\b)", s, re.M):
                    hits.append(fn)
    assert hits == []


def test_the_live_lock_is_unchanged():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
