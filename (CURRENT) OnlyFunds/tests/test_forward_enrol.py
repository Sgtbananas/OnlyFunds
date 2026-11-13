"""I8-lite forward enrolment (research/forward_enrol.py): synthetic market worlds only, offline.

Every test builds its own shadow-tracker snapshots, legacy register and unified registry under tmp_path. No test
reads or writes state/, the real registry, the real shadow runs or the network.
"""
import ast
import copy
import json
import math
import os
import re
import shutil
import sys
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))
import experiment_registry as XR  # noqa: E402
import forward_enrol as FE  # noqa: E402
import round1 as R1  # noqa: E402
from core.research_engine.jobs import canonical, digest_line, sha256_bytes  # noqa: E402

LOCK_T = datetime(2026, 11, 14, 6, 0, tzinfo=timezone.utc)
REG_T = datetime(2026, 11, 13, 1, 0, tzinfo=timezone.utc)
WARM_FROM = date(2026, 5, 1)
D0 = date(2026, 11, 14)                     # first decision bar: closes at 2026-11-15 00:00 UTC, after the lock
MAIN6 = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "LTCUSDT", "ADAUSDT"]
AVAILABLE = MAIN6 + ["LINKUSDT", "ETCUSDT", "NEOUSDT"]
FROZEN_SYMBOLS = sorted(set(FE.frozen_spec()["strategies"]["T50"]["universe"])
                        | set(FE.frozen_spec()["strategies"]["RS3"]["universe"]))


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture(autouse=True)
def _fresh_frozen_cache():
    R1._FRAMES.clear()                      # the frozen code caches indicator frames by a short key
    yield
    R1._FRAMES.clear()


# ---------------------------------------------------------------------------------------------- synthetic market
def market(seed=7, days_fwd=30, sigma=0.02, drift=0.0004, boosts=(), crash=None, symbols=AVAILABLE):
    """Daily bars per symbol from WARM_FROM to D0 + days_fwd - 1: a random walk with optional trend boosts
    (symbol or '*', from_day, to_day, extra daily log return) and an optional gap-down day (open at half the
    previous close)."""
    rng = np.random.default_rng(seed)
    n = (D0 - WARM_FROM).days + days_fwd
    out = {}
    for i, s in enumerate(symbols):
        price, rows = 50.0 + 37.0 * i, []
        for t in range(n):
            d = WARM_FROM + timedelta(days=t)
            r = rng.normal(drift, sigma)
            for sym, a, b, extra in boosts:
                if sym in (s, "*") and a <= d < b:
                    r += extra
            o = price * (1 + rng.normal(0, sigma / 10))
            if crash is not None and d == crash:
                o = price * 0.5
            c = o * math.exp(r)
            h = max(o, c) * (1 + abs(rng.normal(0, sigma / 4)))
            lo = min(o, c) * (1 - abs(rng.normal(0, sigma / 4)))
            rows.append((d.isoformat(), round(o, 6), round(h, 6), round(lo, 6), round(c, 6),
                         round(1e6 * (1 + rng.random()), 3)))
            price = c
        out[s] = rows
    return out


def run_id_for(through):
    return f"{(through + timedelta(days=1)):%Y%m%d}T003006Z"


def write_run(shadow, bars, through, run_id=None, omit=(), extra_symbols=None, with_incomplete=False,
              alter=None, skip_days=None):
    """A shadow-tracker run in the real layout: data/<SYMBOL>_1d.csv (snapshot format) and run.json with each
    file's SHA-256. ``alter``: {(symbol, day): close} replaces a close; ``skip_days``: {symbol: {day, ...}}."""
    run_id = run_id or run_id_for(through)
    rdir = os.path.join(str(shadow), "runs", run_id)
    os.makedirs(os.path.join(rdir, "data"), exist_ok=True)
    status = {}
    universe = dict(bars)
    universe.update(extra_symbols or {})
    for s in FROZEN_SYMBOLS:
        if s not in universe or s in omit:
            status[s] = "no data returned (delisted or not trading)"
            continue
        last = through + timedelta(days=1) if with_incomplete else through
        rows = [r for r in universe[s] if r[0] <= last.isoformat()
                and r[0] not in (skip_days or {}).get(s, set())]
        lines = ["timestamp,created_at,Open,High,Low,Close,Volume,QuoteVolume,Trades"]
        for d, o, h, lo, c, v in rows:
            if alter and (s, d) in alter:
                c = alter[(s, d)]
                h, lo = max(h, c), min(lo, c)
            ms = int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp() * 1000)
            lines.append(f"{d} 00:00:00+00:00,{ms},{o},{h},{lo},{c},{v},{v * c},1000")
        data = ("\n".join(lines) + "\n").encode()
        with open(os.path.join(rdir, "data", f"{s}_1d.csv"), "wb") as f:
            f.write(data)
        status[s] = {"rows": len(rows), "first": rows[0][0], "last_complete_day": rows[-1][0], "missing_days": 0,
                     "sha256": sha256_bytes(data), "stale": False}
    with open(os.path.join(rdir, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"run_id": run_id, "status": "ok", "problems": [], "data_status": status,
                   "evaluated_through_utc_day": through.isoformat()}, f)
    return run_id


# ---------------------------------------------------------------------------------------------- registry fixtures
def _chain(entries):
    lines, prev = [], "0" * 64
    for e in entries:
        line = canonical({**e, "prev_sha256": prev})
        lines.append(line)
        prev = digest_line(line)
    return lines


TRIALS = [("relstrength", {"btc": 0, "lookback": 14, "top_k": 3}),
          ("rs_exits", {"btc": 0, "lookback": 14, "target10": 20, "top_k": 3, "trail10": 0}),
          ("gbm", {"horizon": 5, "thr_pct": 55}),
          ("breakout", {"btc": 0, "entry_n": 240, "exit_n": 60})]


def legacy_register(folder, trials=TRIALS, latest=True):
    os.makedirs(os.path.join(folder, "trials"), exist_ok=True)
    with open(os.path.join(folder, "PROTOCOL.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"gates": {"dev_deflated_sharpe_min": 0.8, "val_holm_alpha": 0.2}}, f)
    entries = []
    for k, (fam, params) in enumerate(trials, 1):
        entries.append({"kind": "trial", "trial_id": f"EXP-{k:06d}", "family": fam, "params": params,
                        "spec_hash": XR.candidate_key(fam, params), "cycle": "c1", "panel_fingerprint": "p" * 64,
                        "protocol_sha256": "q" * 64, "registered_utc": "2026-11-10T00:00:00+00:00"})
    for e in list(entries):
        data = (canonical({"trial_id": e["trial_id"], "main": {"return_pct": 1.0}}) + "\n").encode()
        with open(os.path.join(folder, "trials", e["trial_id"] + ".json"), "wb") as f:
            f.write(data)
        entries.append({"kind": "result", "trial_id": e["trial_id"], "result_sha256": sha256_bytes(data)})
    path = os.path.join(folder, "register.jsonl")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(x + "\n" for x in _chain(entries)))
    if latest:
        os.makedirs(os.path.join(folder, "reports"), exist_ok=True)
        table = [{"trial_id": f"EXP-{k:06d}", "dsr": 0.3 - 0.05 * k, "gate_dev": False, "gate_val": False,
                  "gate_holdout": False, "survivor": False} for k in range(1, len(trials) + 1)]
        with open(os.path.join(folder, "reports", "LATEST.json"), "w", encoding="utf-8") as f:
            json.dump({"cycle": "c1", "table": table, "trials_total": len(trials),
                       "gates_in_force": {"dev_deflated_sharpe_min": 0.8}}, f)
    return path


def make_registry(tmp):
    reg = XR.Registry(str(tmp / "reg"), now_fn=Clock(REG_T))
    reg.init()
    a = legacy_register(str(tmp / "legacy25"))
    b = legacy_register(str(tmp / "legacy50"), trials=TRIALS[:1], latest=False)
    reg.sync_legacy([{"name": "auto25", "kind": "auto_explore_register", "path": a, "universe": "25_coins"},
                     {"name": "auto50", "kind": "auto_explore_register", "path": b, "universe": "top_50"}])
    return str(tmp / "reg")


SPECIALISTS = ["auto25:EXP-000001", "auto25:EXP-000002"]


class World:
    pass


def build_world(tmp, bars=None, horizon=364, decisions_extra=None, specialists=SPECIALISTS, ensemble=None):
    w = World()
    w.tmp, w.bars = tmp, bars or market(boosts=[("ETHUSDT", D0, D0 + timedelta(days=10), 0.03),
                                                ("LINKUSDT", D0, D0 + timedelta(days=10), 0.03),
                                                ("ETHUSDT", D0 + timedelta(days=10), D0 + timedelta(days=15), -0.04),
                                                ("LINKUSDT", D0 + timedelta(days=10), D0 + timedelta(days=15),
                                                 -0.04)])
    w.shadow = tmp / "shadow"
    write_run(w.shadow, w.bars, D0 - timedelta(days=1))
    w.reg = make_registry(tmp)
    w.draft = FE.build_draft(w.reg, str(w.shadow), specialists, ensemble, horizon_days=horizon)
    w.draft_path = str(tmp / "draft.json")
    with open(w.draft_path, "wb") as f:
        f.write(FE.json_bytes(w.draft))
    w.decisions = {"approved_by": "owner (test)", "approval_ref": "test fixture",
                   "approved_draft_sha256": sha256_bytes(open(w.draft_path, "rb").read()),
                   "arms_approved": [a["arm_id"] for a in w.draft["arms"]], "horizon_days": horizon,
                   **(decisions_extra or {})}
    w.decisions_path = str(tmp / "decisions.json")
    with open(w.decisions_path, "w", encoding="utf-8") as f:
        json.dump(w.decisions, f)
    w.state = str(tmp / "study")
    w.study = FE.lock(w.draft_path, w.decisions_path, w.state, w.reg, str(w.shadow), now_fn=Clock(LOCK_T))
    return w


def advance(w, through, **kw):
    rid = write_run(w.shadow, w.bars, through, **kw)
    return FE.ingest(w.state, str(w.shadow), rid, now_fn=Clock(run_time_of(rid)), registry_root=w.reg)


def run_time_of(rid):
    return FE.run_time(rid) + timedelta(minutes=5)


def update(w, state=None, reg=None):
    return FE.update(state or w.state, reg or w.reg, now_fn=Clock(datetime(2026, 12, 31, tzinfo=timezone.utc)))


def clone(w, tmp):
    """A copy of a world's study folder and registry. The snapshot folder is shared, not copied: the study is
    pinned to that folder and refuses to read any other."""
    c = copy.copy(w)
    for name in ("study", "reg"):
        shutil.copytree(str(w.tmp / name), str(tmp / name))
    c.state, c.reg, c.tmp = str(tmp / "study"), str(tmp / "reg"), tmp
    return c


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Locked, then fed 24 daily snapshots, with an update after day 9 and after day 23."""
    w = build_world(tmp_path_factory.mktemp("i8world"))
    w.updates = []
    for k in range(24):
        advance(w, D0 + timedelta(days=k))
        if k in (9, 23):
            w.updates.append(update(w))
    return w


def results_of(w, state=None):
    st = state or w.state
    runs = [json.loads(x) for x in open(os.path.join(st, "runs.jsonl"), encoding="utf-8").read().splitlines()]
    last = [r for r in runs if r.get("kind") == "run"][-1]
    return json.load(open(os.path.join(st, "runs", last["run"], "results.json"), encoding="utf-8"))


# ---------------------------------------------------------------------------------------------- statistics
def test_clopper_pearson_matches_closed_forms_and_the_planning_table():
    assert FE.clopper_pearson_lower(8, 8, 0.80) == pytest.approx(0.2 ** (1 / 8), abs=1e-12)
    # an 80% lower bound needs 14 straight positive fortnights at 95% confidence, and 13 are not enough
    assert FE.clopper_pearson_lower(14, 14, 0.95) >= 0.80 > FE.clopper_pearson_lower(13, 13, 0.95)
    assert FE.clopper_pearson_lower(0, 10, 0.95) == 0.0 and FE.clopper_pearson_upper(10, 10, 0.95) == 1.0
    assert FE.clopper_pearson_upper(0, 10, 0.95) == pytest.approx(1 - 0.05 ** (1 / 10), abs=1e-12)
    lo, hi = FE.clopper_pearson_lower(7, 20, 0.95), FE.clopper_pearson_upper(7, 20, 0.95)
    assert 0 < lo < 7 / 20 < hi < 1 and FE.clopper_pearson_lower(3, 0, 0.9) is None


# ---------------------------------------------------------------------------------------------- draft and records
def test_the_draft_checks_each_specialist_against_its_registry_record(tmp_path):
    bars = market()
    shadow = tmp_path / "shadow"
    write_run(shadow, bars, D0 - timedelta(days=1))
    reg = make_registry(tmp_path)
    d = FE.build_draft(reg, str(shadow), SPECIALISTS)
    arms = {a["arm_id"]: a for a in d["arms"]}
    assert list(arms) == ["SP-EXP-000001", "SP-EXP-000002", "T50", "RS3", "ENS_EQ", "CASH", "BTC_HOLD", "EW_HOLD"]
    rec = arms["SP-EXP-000001"]["record"]
    assert rec["evidence_class"] == XR.EXPLORATORY and rec["outcome"] == "completed"
    assert rec["candidate_key"] == XR.candidate_key("relstrength", {"btc": 0, "lookback": 14, "top_k": 3})
    assert rec["gates"]["available"] and rec["gates"]["passed_dev_gate"] is False
    assert rec["eligible_under_protocol_gates"] is False                # recorded honestly, never upgraded
    assert rec["evidence_label"] == FE.FAILED_GATE_LABEL == "FAILED-GATE / EXPERIMENTAL"
    assert arms["ENS_EQ"]["params"]["members"] == ["SP-EXP-000001", "SP-EXP-000002", "T50", "RS3"]
    assert d["claim_family_rule"]["eligible_arms"] == ["SP-EXP-000001", "SP-EXP-000002", "T50", "RS3", "ENS_EQ"]
    assert arms["SP-EXP-000001"]["universe"]["book_coins"] == MAIN6
    assert all(a["fingerprint"] and len(a["candidate_key"]) == 64 for a in d["arms"])
    assert sorted(d["data"]["available_at_draft"]) == sorted(AVAILABLE)
    for o in ("A", "B"):
        assert d["objectives"][o]["authorised"] is False and d["objectives"][o]["missing"]
    with pytest.raises(FE.I8Error, match="no such trial"):
        FE.build_draft(reg, str(shadow), ["auto25:EXP-000099"])
    with pytest.raises(FE.I8Error, match="history"):
        FE.build_draft(reg, str(shadow), ["auto25:EXP-000003"])         # gbm trains on years of history
    with pytest.raises(FE.I8Error, match="top 50"):
        FE.build_draft(reg, str(shadow), ["auto50:EXP-000001"])         # the forward source has 25 coins only
    with pytest.raises(FE.I8Error, match="warm-up"):
        FE.build_draft(reg, str(shadow), ["auto25:EXP-000004"])         # a 240-day breakout: not enough bars
    with pytest.raises(FE.I8Error, match="ensemble members"):
        FE.build_draft(reg, str(shadow), SPECIALISTS, ensemble=["T50", "CASH"])


# ---------------------------------------------------------------------------------------------- lock
def test_the_lock_registers_one_forward_experiment_per_arm_and_pins_the_warm_up(tmp_path):
    w = build_world(tmp_path)
    st = w.study
    assert st["lock_utc"] == XR.iso(LOCK_T) and st["observations_from"] == "2026-11-15T00:00:00.000000+00:00"
    assert st["first_decision_day"] == "2026-11-14" and st["horizon_end_day"] == "2027-11-13"
    reg = XR.Registry(w.reg)
    v = reg.view()
    study = v.studies[st["study_id"]]
    sm = v.manifests[study["manifest_sha"]]
    assert study["evidence_class"] == XR.FORWARD and sorted(sm["candidates"]) == sorted(
        a["candidate_key"] for a in w.draft["arms"])
    assert sm["decision_rule"].startswith("NOT AUTHORISED") and sm["confidence_procedure"].startswith("NOT")
    exps = {a["arm_id"]: v.experiments[a["exp_id"]] for a in st["arms"]}
    assert all(e["evidence_class"] == XR.FORWARD and e["data_role"] == XR.NEW and e["study_id"] == st["study_id"]
               for e in exps.values())
    assert exps["ENS_EQ"]["depends_on"] == [exps[m]["exp_id"] for m in ["SP-EXP-000001", "SP-EXP-000002", "T50",
                                                                        "RS3"]]
    assert exps["SP-EXP-000001"]["candidate_key"] == v.experiments[v.legacy_trials[("auto25", "EXP-000001")]][
        "candidate_key"]                                                 # the forward arm is the explored candidate
    proto = v.manifests[v.protocols[st["protocol_id"]]["manifest_sha"]]
    assert proto["approved_by"] == "owner (test)" and proto["name"] == "forward:I8-lite.v1"
    warm = json.load(open(os.path.join(w.state, "warmup.json"), encoding="utf-8"))
    assert warm["through_day"] == "2026-11-13" and all(r[-1][0] == "2026-11-13" for r in warm["rows"].values())
    # an open study never blocks an exploratory selection, and its experiments are not part of it
    sel = reg.selection_population(sources=[])
    assert sel["study_experiments_excluded"] == len(st["arms"]) and not set(sel["eligible"]) & {
        a["exp_id"] for a in st["arms"]}
    # a repeated lock is the same lock; the registry is unchanged
    before = open(os.path.join(w.reg, "registry.jsonl"), "rb").read()
    again = FE.lock(w.draft_path, w.decisions_path, w.state, w.reg, str(w.shadow), now_fn=Clock(LOCK_T))
    assert again == st and open(os.path.join(w.reg, "registry.jsonl"), "rb").read() == before


def test_the_lock_needs_the_owners_approval_of_this_exact_draft_and_a_current_snapshot(tmp_path, monkeypatch):
    bars = market()
    shadow = tmp_path / "shadow"
    write_run(shadow, bars, D0 - timedelta(days=2))               # yesterday's run only: the warm-up has a gap
    reg = make_registry(tmp_path)
    draft = FE.build_draft(reg, str(shadow), SPECIALISTS[:1])
    dp = str(tmp_path / "draft.json")
    open(dp, "wb").write(FE.json_bytes(draft))
    good = {"approved_by": "owner", "approval_ref": "ref", "approved_draft_sha256": sha256_bytes(open(dp, "rb").read()),
            "arms_approved": [a["arm_id"] for a in draft["arms"]]}

    def try_lock(dec, now=LOCK_T, state="s"):
        p = str(tmp_path / f"dec_{len(os.listdir(str(tmp_path)))}.json")
        json.dump(dec, open(p, "w"))
        return FE.lock(dp, p, str(tmp_path / state), reg, str(shadow), now_fn=Clock(now))
    with pytest.raises(FE.I8Error, match="approved_by"):
        try_lock({**good, "approved_by": ""})
    with pytest.raises(FE.I8Error, match="exact draft"):
        try_lock({**good, "approved_draft_sha256": "0" * 64})
    with pytest.raises(FE.I8Error, match="arm list"):
        try_lock({**good, "arms_approved": good["arms_approved"][:-1]})
    with pytest.raises(FE.I8Error, match="does not end on 2026-11-13"):
        try_lock(good)
    write_run(shadow, bars, D0 - timedelta(days=1))
    changed = dict(FE.implementation_hashes(), **{"research/round1.py": "0" * 64})
    monkeypatch.setattr(FE, "implementation_hashes", lambda: changed)
    with pytest.raises(FE.I8Error, match="changed since the draft"):
        try_lock(good)
    monkeypatch.undo()
    assert not os.path.exists(str(tmp_path / "s" / "study.json"))     # every refusal wrote no study
    assert XR.Registry(reg).status()["studies"] == 0
    st = try_lock(good)
    assert st["study_id"] == "XS-000001"


# ---------------------------------------------------------------------------------------------- market time
def test_only_bars_closing_after_the_lock_are_forward_observations(world):
    entries = [json.loads(x) for x in open(os.path.join(world.state, "ledger.jsonl"), encoding="utf-8")]
    bars = [e for e in entries if e["kind"] == "bar"]
    lock_t = datetime.fromisoformat(world.study["lock_utc"])
    assert bars and all(datetime.fromisoformat(e["close_utc"]) > lock_t for e in bars)
    assert min(e["day"] for e in bars) == "2026-11-14"
    first = [e for e in bars if e["day"] == "2026-11-14"]
    assert first[0]["close_utc"] == world.study["observations_from"]
    # each bar closed before the snapshot it came from was taken; every coin's days are in order, once each
    for e in bars:
        assert datetime.fromisoformat(e["close_utc"]) <= FE.run_time(e["source"]["run_id"])
    per = {}
    for e in bars:
        per.setdefault(e["symbol"], []).append(e["day"])
    assert all(v == sorted(set(v)) for v in per.values()) and sorted(per) == sorted(AVAILABLE)
    # nothing from before the first decision bar is ever a decision, a fill, a P&L or a statistic
    res = results_of(world)
    for a in res["arms"].values():
        assert a["daily"][0]["day"] == "2026-11-14" and a["daily"][0]["equity_mtm"] == 10000.0
        assert all(t["entry_day"] >= "2026-11-15" for t in a["trades_closed"])
        assert all(p["entry_day"] >= "2026-11-15" for p in a["positions_open"])


def test_incomplete_late_revised_and_foreign_bars_are_refused_and_logged(tmp_path):
    w = build_world(tmp_path)
    d1, d2 = D0, D0 + timedelta(days=1)
    r = advance(w, d1, with_incomplete=True)                     # the run also holds today's unfinished bar
    assert r["added"] == len(AVAILABLE) and set(r["anomalies_added"]) == {"INCOMPLETE_BAR"}
    led = open(os.path.join(w.state, "ledger.jsonl"), "rb").read()
    assert advance(w, d1)["added"] == 0 and open(os.path.join(w.state, "ledger.jsonl"), "rb").read() == led
    # a later snapshot that revises a recorded bar: logged, the first record kept
    r = advance(w, d2, alter={("ETHUSDT", d1.isoformat()): 123.0},
                skip_days={"BNBUSDT": {d2.isoformat()}}, extra_symbols={"XLMUSDT": market(symbols=["XLMUSDT"])[
                    "XLMUSDT"]})
    assert "REVISION" in r["anomalies_added"] and "SYMBOL_OUTSIDE_STUDY" in r["anomalies_added"]
    assert r["added"] == len(AVAILABLE) - 1                         # BNB's day 2 is missing from this snapshot
    eth = [json.loads(x) for x in open(os.path.join(w.state, "ledger.jsonl"))]
    eth = [e for e in eth if e["kind"] == "bar" and e["symbol"] == "ETHUSDT" and e["day"] == d1.isoformat()]
    assert len(eth) == 1 and eth[0]["close"] != 123.0
    # BNB's skipped day arrives after a later day was recorded: refused, never inserted into the past
    advance(w, d2 + timedelta(days=1), skip_days={"BNBUSDT": {d2.isoformat()}})
    r = advance(w, d2 + timedelta(days=2))
    assert "LATE_BAR" in r["anomalies_added"]
    v = FE.verify(w.state, w.reg)
    assert v["ok"] and any("LATE_BAR" in x for x in v["warnings"]) and any("REVISION" in x for x in v["warnings"])
    # an altered snapshot file is refused whole: nothing is read from it, nothing is written
    rid = write_run(w.shadow, w.bars, d2 + timedelta(days=3))
    p = os.path.join(str(w.shadow), "runs", rid, "data", "ETHUSDT_1d.csv")
    open(p, "ab").write(b"\n")
    before = open(os.path.join(w.state, "ledger.jsonl"), "rb").read()
    with pytest.raises(FE.I8Error, match="does not match the SHA-256"):
        FE.ingest(w.state, str(w.shadow), rid, now_fn=Clock(run_time_of(rid)))
    assert open(os.path.join(w.state, "ledger.jsonl"), "rb").read() == before


# ---------------------------------------------------------------------------------------------- point in time
def test_no_decision_uses_a_later_bar_and_a_reported_day_never_changes(world):
    store = FE.Store(world.state)
    entries, _, _ = FE.read_chain(store.ledger_path)
    full_through = FE.evaluation_end(entries, world.study)
    full = FE.compute(store, world.study, entries, full_through)
    cut = max(e["seq"] for e in entries if e["kind"] == "bar" and e["day"] <= "2026-11-24")
    part_entries = [e for e in entries if e["seq"] <= cut]
    part_through = FE.evaluation_end(part_entries, world.study)
    assert part_through == "2026-11-24" < full_through
    R1._FRAMES.clear()
    part = FE.compute(store, world.study, part_entries, part_through)
    for aid in full:
        a = [canonical(r) for r in full[aid]["daily"] if r["day"] <= part_through]
        b = [canonical(r) for r in part[aid]["daily"]]
        assert a == b, aid
    # different futures after a day leave every result up to that day unchanged
    shocked = [dict(e, close=e["close"] * 1.7, high=max(e["high"], e["close"] * 1.7))
               if e["kind"] == "bar" and e["day"] > part_through else e for e in entries]
    R1._FRAMES.clear()
    alt = FE.compute(store, world.study, shocked, full_through)
    for aid in full:
        a = [canonical(r) for r in full[aid]["daily"] if r["day"] <= part_through]
        b = [canonical(r) for r in alt[aid]["daily"] if r["day"] <= part_through]
        assert a == b, aid
    assert any(canonical(full[aid]["daily"][-1]) != canonical(alt[aid]["daily"][-1]) for aid in full)
    # the two runs the world made agree on every day the first one reported
    first, second = world.updates
    assert first["status"] == second["status"] == "ok" and first["evaluated_through"] == "2026-11-23"
    assert second["anomalies"] == []


def test_a_retrospective_change_stops_the_run_and_publishes_nothing(world, tmp_path, monkeypatch):
    w = clone(world, tmp_path)
    advance(w, D0 + timedelta(days=24))
    real = FE.compute

    def drifted(store, study, entries, through):
        out = real(store, study, entries, through)
        out["T50"]["daily"][3]["equity_mtm"] += 1.0
        return out
    monkeypatch.setattr(FE, "compute", drifted)
    report = open(os.path.join(w.state, "REPORT_LATEST.md"), "rb").read()
    r = update(w)
    assert r["status"] == "STOPPED" and r["anomalies"] and "RETROSPECTIVE_CHANGE: arm T50" in r["anomalies"][0]
    assert open(os.path.join(w.state, "REPORT_LATEST.md"), "rb").read() == report
    assert any("stopped" in x for x in FE.verify(w.state, w.reg, recompute=False)["warnings"])


# ---------------------------------------------------------------------------------------------- fingerprints
def test_a_changed_strategy_version_or_altered_registry_stops_tracking(world, tmp_path, monkeypatch):
    w = clone(world, tmp_path)
    advance(w, D0 + timedelta(days=24))
    changed = dict(FE.implementation_hashes(), **{"research/auto_explore.py": "1" * 64})
    monkeypatch.setattr(FE, "implementation_hashes", lambda: changed)
    with pytest.raises(FE.I8Error, match="implementing files changed"):
        update(w)
    with pytest.raises(FE.I8Error, match="implementing files changed"):
        FE.ingest(w.state, str(w.shadow), now_fn=Clock(datetime(2026, 12, 31, tzinfo=timezone.utc)))
    monkeypatch.undo()
    # a study file edited after the lock no longer matches what the registry locked
    sp = os.path.join(w.state, "study.json")
    original = open(sp, "rb").read()
    st = json.loads(original)
    st["manifest"]["i8"]["arms"][0]["params"]["top_k"] = 5
    open(sp, "wb").write(FE.json_bytes(st))
    with pytest.raises(FE.I8Error, match="does not match the study the registry locked"):
        update(w)
    open(sp, "wb").write(original)
    # an arm whose registered experiment already has an outcome holds no permit
    reg = XR.Registry(w.reg, now_fn=Clock(datetime(2026, 12, 1, tzinfo=timezone.utc)))
    reg.record_outcome(w.study["arms"][-1]["exp_id"], "abandoned", reason="test")
    with pytest.raises(FE.I8Error, match="already has an outcome"):
        update(w)
    # a damaged registry refuses everything
    open(os.path.join(w.reg, "registry.jsonl"), "ab").write(b'{"kind":"forged"}\n')
    with pytest.raises(FE.I8Error, match="registry"):
        update(w)
    assert not FE.verify(w.state, w.reg)["ok"]


# ---------------------------------------------------------------------------------------------- interruption
def test_an_interrupted_ingest_or_update_resumes_without_duplicates(world, tmp_path):
    clean = clone(world, tmp_path / "a")
    torn = clone(world, tmp_path / "b")
    day = D0 + timedelta(days=24)
    advance(clean, day)
    clean_run = update(clean)
    # torn final ledger record: everything refuses until it is quarantined
    lp = os.path.join(torn.state, "ledger.jsonl")
    open(lp, "ab").write(b'{"kind":"bar","symbol":"BTC')
    with pytest.raises(FE.I8Error, match="incomplete"):
        advance(torn, day)
    with pytest.raises(FE.I8Error, match="incomplete"):
        update(torn)
    rec = FE.recover(torn.state)
    assert rec["recovered"] == {"ledger.jsonl": len(b'{"kind":"bar","symbol":"BTC')}
    assert os.listdir(os.path.join(torn.state, "quarantine"))
    assert FE.recover(torn.state)["recovered"] == {}                # safe to repeat
    advance(torn, day)
    advance(torn, day)                                              # repeated: adds nothing

    def bars(st):
        return [(e["symbol"], e["day"], e["close"]) for e in
                (json.loads(x) for x in open(os.path.join(st, "ledger.jsonl"))) if e["kind"] == "bar"]
    assert bars(torn.state) == bars(clean.state)
    # a run interrupted after writing its results but before its record: set aside and redone
    key = clean_run["run"].split("-")[0]
    entries, head, _ = FE.read_chain(lp)
    rdir = os.path.join(torn.state, "runs", f"{len(entries):06d}-{head[:12]}")
    os.makedirs(rdir)
    open(os.path.join(rdir, "results.json"), "w").write("{partial")
    r = update(torn)
    assert r["status"] == "ok" and os.listdir(os.path.join(torn.state, "runs_incomplete"))
    assert update(torn)["status"] == "unchanged"                   # one run per ledger head
    assert results_of(torn)["arms"] and int(key) > 0
    a, b = results_of(clean)["arms"], results_of(torn)["arms"]
    assert {k: v["daily"] for k, v in a.items()} == {k: v["daily"] for k, v in b.items()}
    v = FE.verify(torn.state, torn.reg)
    assert v["ok"] and v["latest_run_recomputed_identically"] is True


# ---------------------------------------------------------------------------------------------- accounting
def test_costs_are_accounted_and_the_books_reconcile(world):
    res = results_of(world)
    acct = world.study["manifest"]["i8"]["account"]
    fee, slip = acct["costs"]["fee_per_side"], acct["costs"]["slippage"]
    traded = 0
    for aid, a in res["arms"].items():
        s = a["summary"]
        assert s["gross_pnl"] - s["fees_paid"] - s["slippage_paid"] == pytest.approx(s["net_pnl_mtm"], abs=1e-6)
        assert s["net_pnl_liq"] == pytest.approx(s["net_pnl_mtm"] - s["estimated_closing_costs"], abs=1e-6)
        assert s["unrealised_pnl"] == pytest.approx(s["net_pnl_mtm"] - s["realised_pnl"], abs=1e-6)
        assert s["external_cash_flows"] == 0.0 and s["capital_usdt"] == 10000.0
        realised = sum(t["pnl"] for t in a["trades_closed"])
        assert s["realised_pnl"] == pytest.approx(realised, abs=1e-6)
        last = a["daily"][-1]
        assert last["closing_cost_est"] == pytest.approx(last["position_value"] * (slip + fee - slip * fee), rel=1e-12)
        traded += s["positions_closed"]
    assert traded > 0 and res["arms"]["SP-EXP-000001"]["summary"]["fees_paid"] > 0
    cash = res["arms"]["CASH"]
    assert all(r["equity_liq"] == 10000.0 for r in cash["daily"]) and cash["summary"]["fees_paid"] == 0.0
    # BTC buy-and-hold by hand: 30% of the capital at the first open after the first decision close
    btc = [r for r in world.bars["BTCUSDT"]]
    day1 = {r[0]: r for r in btc}[(D0 + timedelta(days=1)).isoformat()]
    fill = day1[1] * (1 + slip)
    qty = 3000.0 / fill
    last_day = res["evaluated_through"]
    close = {r[0]: r for r in btc}[last_day][4]
    h = res["arms"]["BTC_HOLD"]
    assert h["positions_open"][0]["qty"] == pytest.approx(qty, rel=1e-12)
    assert h["summary"]["fees_paid"] == pytest.approx(3000.0 * fee, rel=1e-12)
    expect = 10000.0 - 3000.0 - 3000.0 * fee + qty * close
    assert h["daily"][-1]["equity_mtm"] == pytest.approx(expect, rel=1e-12)
    assert h["summary"]["equity_liq_end"] == pytest.approx(expect - qty * close * (slip + fee - slip * fee), rel=1e-12)


def test_portfolio_limits_hold_and_a_halt_is_permanent():
    acct = FE.account_spec(FE.frozen_spec())
    crash = D0 + timedelta(days=8)
    bars = market(seed=11, days_fwd=16, sigma=0.006, drift=0.0,
                  boosts=[("*", D0 - timedelta(days=40), crash, 0.012)], crash=crash)
    rows = {s: [list(r) for r in v] for s, v in bars.items()}
    through = (D0 + timedelta(days=15)).isoformat()
    frames = FE.frames_from(rows, AVAILABLE, through)
    end = (D0 + timedelta(days=16)).isoformat()
    spec = {"arm_id": "X", "kind": "specialist", "family": "relstrength", "params": {"btc": 0, "lookback": 14,
                                                                                       "top_k": 3},
            "universe": {"signal_coins": AVAILABLE, "book_coins": MAIN6}}
    t50 = {"arm_id": "T50", "kind": "frozen", "family": "frozen_T50",
           "params": {"strategy": "T50", "frozen_fingerprint": FE.frozen_spec()["fingerprints"]["T50"]},
           "universe": {"coins": AVAILABLE}}
    for b in (FE.run_specialist(spec, frames, D0.isoformat(), end, 10000.0, acct),
              FE.run_frozen(t50, frames, D0.isoformat(), end, 10000.0, acct)):
        assert b.halted_on is not None and b.halted_on == pd.Timestamp(crash, tz="UTC")
        t = FE.daily_table(b)
        assert t["drawdown_mtm_pct"].max() >= 10.0
        assert (b.n_open <= 3).all()
        assert all(f["day"] <= crash.isoformat() for f in b.fills)       # no entry after the halt, ever
        assert len(b.closed) and (b.closed["notional_pct_at_entry"] <= 10.0 + 1e-6).all()   # 10% of equity


# ---------------------------------------------------------------------------------------------- arms
def test_the_static_ensemble_is_the_sum_of_equal_capital_sleeves(world):
    store = FE.Store(world.state)
    entries, _, _ = FE.read_chain(store.ledger_path)
    through = FE.evaluation_end(entries, world.study)
    man = world.study["manifest"]["i8"]
    arms = {a["arm_id"]: a for a in man["arms"]}
    frames = FE.frames_from(FE.panel_rows(store, world.study, entries), man["arms"][0]["universe"]["signal_coins"],
                            through)
    days = pd.date_range(pd.Timestamp(D0, tz="UTC"), pd.Timestamp(through, tz="UTC"), freq="D")
    end = (pd.Timestamp(through) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    members = arms["ENS_EQ"]["params"]["members"]
    sleeves = [FE.run_arm(arms[m], arms, frames, days, D0.isoformat(), end, 2500.0, man["account"]) for m in members]
    ens = FE.run_arm(arms["ENS_EQ"], arms, frames, days, D0.isoformat(), end, 10000.0, man["account"])
    assert np.allclose(ens.equity.to_numpy(), sum(s.equity for s in sleeves).to_numpy(), rtol=0, atol=1e-9)
    assert (ens.n_open == sum(s.n_open for s in sleeves)).all() and ens.equity.iloc[0] == 10000.0
    assert len(ens.fills) == sum(len(s.fills) for s in sleeves)
    res = results_of(world)["arms"]["ENS_EQ"]
    assert res["daily"][-1]["equity_mtm"] == pytest.approx(float(ens.equity.iloc[-1]), abs=1e-9)
    assert "halted_sleeves" in res["daily"][0]


def test_every_arm_is_measured_on_the_same_days_ledger_and_costs(world):
    res = results_of(world)
    days = [r["day"] for r in res["arms"]["CASH"]["daily"]]
    assert days[0] == "2026-11-14" and days[-1] == res["evaluated_through"]
    assert len(days) == (pd.Timestamp(days[-1]) - pd.Timestamp(days[0])).days + 1
    for aid, a in res["arms"].items():
        assert [r["day"] for r in a["daily"]] == days, aid
        assert a["summary"]["first_day"] == days[0] and a["summary"]["last_day"] == days[-1]
    assert set(res["arms"]) == {a["arm_id"] for a in world.study["arms"]}
    entries, head, _ = FE.read_chain(os.path.join(world.state, "ledger.jsonl"))
    assert res["ledger_head"] == head and res["ledger_seq"] == len(entries)


# ---------------------------------------------------------------------------------------------- objectives
def table(liq, flows=None, n_open=None, halted=None):
    n = len(liq)
    days = pd.date_range("2026-11-14", periods=n, freq="D", tz="UTC")
    return pd.DataFrame({"equity_liq": liq, "external_flow": flows or [0.0] * n, "n_open": n_open or [1] * n,
                         "halted": halted or [False] * n}, index=days)


TEST_ARMS = ([{"arm_id": a, "kind": "specialist"} for a in ("S1", "S2", "S3")]
             + [{"arm_id": "T50", "kind": "frozen"}, {"arm_id": "ENS", "kind": "ensemble"},
                {"arm_id": "CASH", "kind": "baseline"}, {"arm_id": "BTC_HOLD", "kind": "baseline"}])
FIVE = ["S1", "S2", "S3", "T50", "ENS"]


def auth_a(family, **kw):
    """A complete Objective A definition with a machine-readable claim family (synthetic, for tests only)."""
    return {"outcome_threshold_usdt": 0.0, "halt_window_rule": "counts_as_failure",
            "no_trade_window_rule": "excluded", "operating_costs_usdt_per_window": 0.0,
            "confidence_procedure": "clopper_pearson_one_sided", "confidence_level": 0.8, "min_windows": 8,
            "multiplicity": {"method": "bonferroni", "family": list(family)}, "decision_point": "horizon_end", **kw}


def auth_b(family, **kw):
    return {"principal_definition": "starting capital (test)", "principal_usdt": 10000.0,
            "acceptance_rule": {"weekly_return_at_least": 0.20, "min_probability_lower_bound": 0.5},
            "confidence_procedure": "clopper_pearson_one_sided", "confidence_level": 0.9, "min_weeks": 4,
            "multiplicity": {"method": "bonferroni", "family": list(family)}, "decision_point": "horizon_end", **kw}


def test_objectives_a_and_b_are_measured_separately_and_claims_need_authorisation():
    # 9 fortnights: each +100 except the 4th (-50); a deposit inside the 6th is not profit
    liq, v, flows = [10000.0], 10000.0, [0.0]
    for k in range(9 * 14):
        step = (100.0 if (k // 14) != 3 else -50.0) / 14
        dep = 1000.0 if k == 5 * 14 + 3 else 0.0
        v += step + dep
        liq.append(v)
        flows.append(dep)
    t = table(liq, flows=flows)
    fort = FE.windows(t, 14, set())
    assert len(fort) == 9 and [w["net"] > 0 for w in fort] == [True] * 3 + [False] + [True] * 5
    assert fort[5]["external_flow"] == 1000.0 and fort[5]["net"] == pytest.approx(100.0)
    weeks = FE.windows(t, 7, set())
    none = FE.objectives_from(None, TEST_ARMS)
    a = FE.objective_a(fort, none["A"], True, "S1")
    assert a["claim"] == FE.NOT_AUTHORISED and a["positive"] == 8 and a["windows_complete"] == 9
    assert a["lower_bound"] is None and "confidence_level" in a["reason"]
    b = FE.objective_b(weeks, none["B"], 10000.0, True, "S1")
    assert b["claim"] == FE.NOT_AUTHORISED and b["weeks_complete"] == 18 and b["weeks_ge_20pct"] == 0
    assert b["principal_basis"].startswith("the paper account's starting capital")
    obj = FE.objectives_from({"objective_A": auth_a(["S1"]), "objective_B": auth_b(["S1"])}, TEST_ARMS)
    assert obj["A"]["authorised"] and obj["B"]["authorised"]
    early = FE.objective_a(fort[:7], obj["A"], False, "S1")
    assert early["claim"] == FE.INSUFFICIENT                       # 7 windows < the declared minimum of 8
    interim = FE.objective_a(fort, obj["A"], False, "S1")
    assert interim["claim"].startswith(FE.INTERIM) and interim["lower_bound"] is not None
    final = FE.objective_a(fort, obj["A"], True, "S1")
    assert final["lower_bound"] == pytest.approx(FE.clopper_pearson_lower(8, 9, 0.8))   # a family of one: k = 1
    assert final["claim"] == ("PASS" if final["lower_bound"] >= 0.80 else "FAIL") == "FAIL"
    # Objective B's definition never changes Objective A, and the reverse
    other = FE.objectives_from({"objective_A": auth_a(["S1"])}, TEST_ARMS)
    assert FE.objective_a(fort, other["A"], True, "S1") == final
    assert FE.objective_b(weeks, other["B"], 10000.0, True, "S1")["claim"] == FE.NOT_AUTHORISED
    fb = FE.objective_b(weeks, obj["B"], 10000.0, True, "S1")
    assert fb["claim"] == "FAIL" and fb["lower_bound"] == 0.0
    # halt windows count as failures and no-trade windows are excluded, as declared
    t2 = table(liq, flows=flows, halted=[False] * 100 + [True] * (len(liq) - 100),
               n_open=[1] * 50 + [0] * (len(liq) - 50))
    f2 = FE.windows(t2, 14, set())
    a2 = FE.objective_a(f2, obj["A"], True, "S1")
    assert a2["halt_windows"] == sum(w["halted"] for w in f2) > 0 and a2["no_trade_windows"] > 0
    assert a2["windows_counted"] == len(f2) - sum(1 for w in f2 if not w["halted"] and not w["traded"])
    bad = FE.objectives_from({"objective_A": auth_a(["S1"], confidence_level="high")}, TEST_ARMS)
    assert not bad["A"]["authorised"] and bad["A"]["missing"]


def test_the_multiple_testing_correction_is_enforced_from_the_claim_family():
    wins = [{"net": 50.0, "halted": False, "traded": True} for _ in range(13)]
    one = FE.objectives_from({"objective_A": auth_a(["S1"], confidence_level=0.90, min_windows=13)}, TEST_ARMS)["A"]
    five = FE.objectives_from({"objective_A": auth_a(FIVE, confidence_level=0.90, min_windows=13)}, TEST_ARMS)["A"]
    assert five["authorised"] and five["effective_confidence_level"] == pytest.approx(0.98)
    a1, a5 = FE.objective_a(wins, one, True, "S1"), FE.objective_a(wins, five, True, "S1")
    # 13 of 13 positive fortnights at 90%: PASS uncorrected (0.83768), FAIL with Bonferroni over 5 arms (0.74013)
    assert round(a1["lower_bound"], 5) == 0.83768 and a1["claim"] == "PASS"
    assert a5["lower_bound"] == pytest.approx(0.02 ** (1 / 13), abs=1e-12) and round(a5["lower_bound"], 5) == 0.74013
    assert a5["claim"] == "FAIL" and a5["lower_bound"] < FE.OWNER_TARGET_A
    assert a5["effective_confidence_level"] == pytest.approx(0.98) and a5["claim_family_size"] == 5
    assert a5["confidence_level"] == 0.90 and a5["claim_family"] == FIVE and a5["multiplicity"] == "bonferroni"
    # an arm outside the family is withheld, measurements kept
    out = FE.objective_a(wins, five, True, "BTC_HOLD")
    assert out["claim"] == FE.WITHHELD and out["lower_bound"] is None and out["positive"] == 13
    # unsupported, incomplete or inconsistent rules withhold every claim of the objective
    for rule in ("Bonferroni across 5 arms", {"method": "holm", "family": FIVE}, {"method": "bonferroni"},
                 {"method": "bonferroni", "family": []}, {"method": "bonferroni", "family": ["S1", "S1"]},
                 {"method": "bonferroni", "family": ["S1", "CASH"]}, {"method": "bonferroni", "family": ["S1", "ZZ"]},
                 {"method": "bonferroni", "family": FIVE, "alpha": 0.1}):
        spec = FE.objectives_from({"objective_A": auth_a(FIVE, multiplicity=rule)}, TEST_ARMS)["A"]
        assert not spec["authorised"] and spec["effective_confidence_level"] is None, rule
        r = FE.objective_a(wins, spec, True, "S1")
        assert r["claim"] == FE.NOT_AUTHORISED and r["lower_bound"] is None and r["positive"] == 13, rule
    unchecked = FE.objectives_from({"objective_A": auth_a(FIVE)}, None)["A"]
    assert not unchecked["authorised"] and "arm list" in " ".join(unchecked["missing"])
    # A and B carry their own families and never affect each other
    both = FE.objectives_from({"objective_A": auth_a(FIVE, confidence_level=0.90, min_windows=13),
                               "objective_B": auth_b(["S2"])}, TEST_ARMS)
    assert FE.objective_a(wins, both["A"], True, "S1") == a5
    weeks = [{"net": 2500.0, "halted": False, "traded": True} for _ in range(6)]
    b = FE.objective_b(weeks, both["B"], 10000.0, True, "S2")
    assert b["effective_confidence_level"] == pytest.approx(0.90) and b["claim_family"] == ["S2"]
    assert FE.objective_b(weeks, both["B"], 10000.0, True, "S1")["claim"] == FE.WITHHELD
    assert FE.objective_b(weeks, FE.objectives_from({"objective_B": auth_b(["S2"])}, TEST_ARMS)["B"], 10000.0,
                          True, "S2") == b


def test_the_report_shows_measurements_with_unauthorised_claims(world):
    res = results_of(world)
    for a in res["arms"].values():
        assert a["objective_A"]["claim"] == FE.NOT_AUTHORISED and a["objective_B"]["claim"] == FE.NOT_AUTHORISED
        assert a["objective_A"]["windows_complete"] == 1 and a["objective_B"]["weeks_complete"] == 3
        assert a["fortnights"][0]["from_close_of"] == "2026-11-14" and a["fortnights"][0]["to_close_of"] == "2026-11-28"
    txt = open(os.path.join(world.state, "REPORT_LATEST.md"), encoding="utf-8").read()
    assert FE.LABEL in txt and "NOT AUTHORISED" in txt and "Objective A" in txt and "Objective B" in txt
    assert "PASS" not in txt


# ---------------------------------------------------------------------------------------------- the end
FAMILY = ["SP-EXP-000001", "T50", "RS3", "ENS_EQ"]


def test_finalise_records_each_outcome_after_the_horizon(tmp_path):
    w = build_world(tmp_path, horizon=7, specialists=SPECIALISTS[:1], ensemble=["SP-EXP-000001", "T50"],
                    decisions_extra={"objective_A": auth_a(FAMILY), "objective_B": auth_b(FAMILY)})
    sm = w.study["manifest"]
    assert sm["decision_rule"].startswith("objective claims only as authorised")
    assert sm["confidence_procedure"] == {"A": "clopper_pearson_one_sided", "B": "clopper_pearson_one_sided"}
    proto = XR.Registry(w.reg).view().manifests[w.study["protocol_id"]]
    assert proto["gates"]["objective_A"]["confidence_level"] == 0.8 and proto["gates"]["objective_A"]["authorised"]
    assert proto["multiplicity"]["A"] == {"claim_family": {"method": "bonferroni", "arms": FAMILY},
                                          "effective_confidence_level": pytest.approx(1 - 0.2 / 4)}
    for k in range(10):
        advance(w, D0 + timedelta(days=k))
    again = advance(w, D0 + timedelta(days=9), extra_symbols={"XLMUSDT": market(symbols=["XLMUSDT"])["XLMUSDT"]})
    assert again["anomalies_added"] == ["SYMBOL_OUTSIDE_STUDY"]
    assert advance(w, D0 + timedelta(days=10), extra_symbols={"XLMUSDT": market(symbols=["XLMUSDT"])["XLMUSDT"]})[
        "anomalies_added"] == []                                       # logged once, not on every snapshot
    assert max(e["day"] for e in (json.loads(x) for x in open(os.path.join(w.state, "ledger.jsonl")))
               if e["kind"] == "bar") == "2026-11-21"                  # nothing past the horizon is ingested
    with pytest.raises(FE.I8Error, match="no run has been made"):
        FE.finalise(w.state, w.reg)
    r = update(w)
    assert r["evaluated_through"] == "2026-11-21"
    res = results_of(w)
    for aid, a in res["arms"].items():                                  # authorised, but far below the minimum
        want = FE.INSUFFICIENT if aid in FAMILY else FE.WITHHELD        # baselines are never in a claim family
        assert a["objective_A"]["claim"] == want and a["objective_A"]["windows_complete"] == 0
        assert a["objective_B"]["claim"] == want and a["objective_B"]["weeks_complete"] == 1
    fin = FE.finalise(w.state, w.reg)
    assert set(fin["finalised"]) == {a["arm_id"] for a in w.study["arms"]} and fin["already_recorded"] == []
    reg = XR.Registry(w.reg)
    v = reg.view()
    assert all(v.outcomes[a["exp_id"]]["status"] == "completed" for a in w.study["arms"])
    with pytest.raises(FE.I8Error, match="already has an outcome"):
        update(w)
    # study results never enter ordinary selection, even once finalised
    sel = reg.selection_population(sources=[])
    assert sel["study_experiments_excluded"] == len(w.study["arms"])
    assert not set(sel["eligible"]) & {a["exp_id"] for a in w.study["arms"]}
    assert reg.verify()["ok"]


def finalise_world(tmp):
    """A 7-day study with no specialists (6 arms), fed to the horizon end and updated once: ready to finalise."""
    w = build_world(tmp, horizon=7, specialists=[])
    for k in range(8):
        advance(w, D0 + timedelta(days=k))
    assert update(w)["evaluated_through"] == "2026-11-21"
    return w


def outcomes(w):
    """How many of the study's arms hold an outcome (the synthetic legacy trials have outcomes of their own)."""
    v = XR.Registry(w.reg).view()
    return sum(1 for a in w.study["arms"] if a["exp_id"] in v.outcomes)


def study_outcome_shas(w):
    v = XR.Registry(w.reg).view()
    return {a["exp_id"]: v.outcomes[a["exp_id"]]["result_sha"] for a in w.study["arms"] if a["exp_id"] in v.outcomes}


def latest_run_dir(w):
    return os.path.join(w.state, "runs", [json.loads(x) for x in open(os.path.join(w.state, "runs.jsonl"))
                                          if json.loads(x).get("kind") == "run"][-1]["run"])


def test_finalise_refuses_altered_stale_or_stopped_evidence_and_writes_nothing(tmp_path, monkeypatch):
    base = finalise_world(tmp_path / "base")
    assert len(base.study["arms"]) == 6 and outcomes(base) == 0
    # 1. a changed CASH result: verify rejects it, and finalise writes zero outcomes
    w = clone(base, tmp_path / "cash")
    p = os.path.join(latest_run_dir(w), "results.json")
    res = json.load(open(p, encoding="utf-8"))
    res["arms"]["CASH"]["summary"]["net_pnl_liq"] = 999.0
    res["arms"]["CASH"]["objective_A"]["claim"] = "PASS"
    open(p, "wb").write(FE.json_bytes(res))
    v = FE.verify(w.state, w.reg)
    assert not v["ok"] and any("results.json missing or altered" in x for x in v["problems"])
    with pytest.raises(FE.I8Error, match="nothing written.*altered"):
        FE.finalise(w.state, w.reg)
    assert outcomes(w) == 0
    # 2. the same change with every recorded hash rewritten to match: it no longer reproduces from the ledger
    w = clone(base, tmp_path / "forged")
    rdir = latest_run_dir(w)
    data = FE.json_bytes(res)
    open(os.path.join(rdir, "results.json"), "wb").write(data)
    rec = json.load(open(os.path.join(rdir, "run.json"), encoding="utf-8"))
    rec["results_sha256"] = sha256_bytes(data)
    open(os.path.join(rdir, "run.json"), "wb").write(FE.json_bytes(rec))
    rp = os.path.join(w.state, "runs.jsonl")
    lines = open(rp, encoding="utf-8").read().splitlines()
    last = json.loads(lines[-1])
    last["results_sha256"] = sha256_bytes(data)
    lines[-1] = canonical(last)                                         # the chain still holds: nothing points at it
    open(rp, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    assert FE.read_chain(rp)[2] == []
    assert not FE.verify(w.state, w.reg)["ok"]
    with pytest.raises(FE.I8Error, match="do not reproduce byte for byte"):
        FE.finalise(w.state, w.reg)
    assert outcomes(w) == 0
    # 3. stale: the ledger changed after the terminal run (here a coin missing from a later snapshot)
    w = clone(base, tmp_path / "stale")
    assert advance(w, D0 + timedelta(days=8), omit=("BNBUSDT",))["anomalies_added"] == ["SYMBOL_MISSING"]
    with pytest.raises(FE.I8Error, match="stale"):
        FE.finalise(w.state, w.reg)
    assert outcomes(w) == 0
    assert update(w)["status"] == "ok"                                  # a fresh run on the current ledger
    assert len(FE.finalise(w.state, w.reg)["finalised"]) == 6
    # 4. stopped: the latest run reported a retrospective change
    w = clone(base, tmp_path / "stopped")
    advance(w, D0 + timedelta(days=8), omit=("BNBUSDT",))
    real = FE.compute

    def drifted(store, study, entries, through):
        out = real(store, study, entries, through)
        out["CASH"]["daily"][2]["equity_mtm"] += 1.0
        return out
    monkeypatch.setattr(FE, "compute", drifted)
    assert update(w)["status"] == "STOPPED"
    monkeypatch.undo()
    with pytest.raises(FE.I8Error, match="STOPPED"):
        FE.finalise(w.state, w.reg)
    assert outcomes(w) == 0
    # 5. not terminal: a run before the horizon end
    w = build_world(tmp_path / "early", horizon=7, specialists=[])
    advance(w, D0)
    assert update(w)["evaluated_through"] == "2026-11-14"
    with pytest.raises(FE.I8Error, match="not the horizon end"):
        FE.finalise(w.state, w.reg)
    assert outcomes(w) == 0


def test_finalise_recovers_idempotently_after_a_partial_write(tmp_path, monkeypatch):
    base = finalise_world(tmp_path / "base")
    clean = clone(base, tmp_path / "clean")
    FE.finalise(clean.state, clean.reg)
    expected = study_outcome_shas(clean)
    assert len(expected) == 6
    w = clone(base, tmp_path / "partial")
    real, calls = XR.Registry.record_outcome, {"n": 0}

    def crash_on_third(self, exp_id, status, result=None, reason=""):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated crash")
        return real(self, exp_id, status, result, reason)
    monkeypatch.setattr(XR.Registry, "record_outcome", crash_on_third)
    with pytest.raises(RuntimeError, match="simulated crash"):
        FE.finalise(w.state, w.reg)
    monkeypatch.undo()
    assert outcomes(w) == 2
    r = FE.finalise(w.state, w.reg)
    assert len(r["already_recorded"]) == 2 and len(r["finalised"]) == 4
    assert study_outcome_shas(w) == expected                            # identical to an uninterrupted finalisation
    before = open(os.path.join(w.reg, "registry.jsonl"), "rb").read()
    again = FE.finalise(w.state, w.reg)
    assert again["finalised"] == {} and len(again["already_recorded"]) == 6
    assert open(os.path.join(w.reg, "registry.jsonl"), "rb").read() == before
    # an arm that already holds a different outcome: refused before any write
    w2 = clone(base, tmp_path / "conflict")
    XR.Registry(w2.reg, now_fn=Clock(datetime(2026, 12, 1, tzinfo=timezone.utc))).record_outcome(
        w2.study["arms"][0]["exp_id"], "completed", {"forged": True})
    before = open(os.path.join(w2.reg, "registry.jsonl"), "rb").read()
    with pytest.raises(FE.I8Error, match="nothing written.*different outcome"):
        FE.finalise(w2.state, w2.reg)
    assert open(os.path.join(w2.reg, "registry.jsonl"), "rb").read() == before and outcomes(w2) == 1


def test_study_json_operational_fields_are_bound_to_the_registered_manifest(tmp_path):
    base = build_world(tmp_path / "base", horizon=7, specialists=[])
    assert base.study["horizon_end_day"] == "2026-11-21" and base.study["first_decision_day"] == "2026-11-14"
    assert FE.check_study(FE.Store(base.state), XR.Registry(base.reg))[1] == []

    def tampered(name, change, after=None):
        w = clone(base, tmp_path / name)
        if after:
            after(w)
        p = os.path.join(w.state, "study.json")
        s = json.load(open(p, encoding="utf-8"))
        change(s, w)
        open(p, "wb").write(FE.json_bytes(s))
        return w

    def problems(w):
        return FE.check_study(FE.Store(w.state), XR.Registry(w.reg))[1]
    # the reproduction: only the top-level horizon shortened to the first decision day, after a legitimate
    # ingest and update of that first bar; finalise must write nothing
    def first_bar(w):
        advance(w, D0)
        assert update(w)["evaluated_through"] == "2026-11-14"
    w = tampered("horizon", lambda s, w: s.update(horizon_end_day=s["first_decision_day"]), after=first_bar)
    assert any("horizon_end_day differs from the registered manifest" in x for x in problems(w))
    with pytest.raises(FE.I8Error, match="horizon_end_day"):
        FE.finalise(w.state, w.reg)
    assert outcomes(w) == 0
    with pytest.raises(FE.I8Error, match="horizon_end_day"):
        update(w)
    with pytest.raises(FE.I8Error, match="horizon_end_day"):
        advance(w, D0 + timedelta(days=1))
    # warm-up rewritten together with its local hash; implementation pins cleared
    def new_warmup(s, w):
        wp = os.path.join(w.state, "warmup.json")
        doc = json.load(open(wp, encoding="utf-8"))
        doc["rows"]["BTCUSDT"][-1][4] *= 1.5
        open(wp, "wb").write(FE.json_bytes(doc))
        s["warmup_sha256"] = sha256_bytes(open(wp, "rb").read())
    w = tampered("warmup", new_warmup)
    assert {"study.json's warmup_sha256 differs from the registered manifest",
            "warmup.json is missing or differs from the registered warm-up pin"} <= set(problems(w))
    w = tampered("pins", lambda s, w: s.update(implementation_sha256={}))
    assert "study.json's implementation_sha256 differs from the registered manifest" in problems(w)
    # the arm-to-experiment mapping: swapped, dropped, an unregistered arm, another experiment in the study
    def swap(s, w):
        s["arms"][0]["exp_id"], s["arms"][1]["exp_id"] = s["arms"][1]["exp_id"], s["arms"][0]["exp_id"]
    cases = {"swap": (swap, "does not match the registered arm and experiment"),
             "drop": (lambda s, w: s.update(arms=s["arms"][:-1]), "not exactly the registered arms"),
             "first_day": (lambda s, w: s.update(first_decision_day="2026-11-15"), "first_decision_day differs"),
             "protocol": (lambda s, w: s.update(protocol_id="0" * 64), "protocol_id differs"),
             "shadow": (lambda s, w: s.update(shadow_dir=str(tmp_path / "elsewhere")), "shadow_dir differs")}
    for name, (change, expect) in cases.items():
        w = tampered(name, change)
        assert any(expect in x for x in problems(w)), (name, problems(w))
        with pytest.raises(FE.I8Error):
            update(w)
        assert not FE.verify(w.state, w.reg)["ok"]
    w = clone(base, tmp_path / "extra")
    reg = XR.Registry(w.reg, now_fn=Clock(LOCK_T))
    v = reg.view()
    e = v.experiments[w.study["arms"][-1]["exp_id"]]
    reg.register_experiment({**v.manifests[e["manifest_sha"]], "universe": "i8:another universe"},
                            study_id=w.study["study_id"])
    assert any("not exactly the study's registered experiments" in x for x in problems(w))
    # the untouched study still passes, and every refusal above wrote no outcome anywhere
    assert FE.check_study(FE.Store(base.state), XR.Registry(base.reg))[1] == [] and outcomes(base) == 0


def test_ingest_reads_only_the_snapshot_folder_the_study_was_locked_on(tmp_path, capsys):
    w = build_world(tmp_path)
    assert FE.same_dir(w.study["shadow_dir"], str(w.shadow))
    assert w.study["manifest"]["i8"]["shadow_dir"] == w.study["shadow_dir"]
    other = tmp_path / "other_shadow"
    rid = write_run(other, w.bars, D0)                                  # a perfectly valid snapshot elsewhere
    led = os.path.join(w.state, "ledger.jsonl")
    with pytest.raises(FE.I8Error, match="not the folder this study was locked on"):
        FE.ingest(w.state, str(other), rid, now_fn=Clock(run_time_of(rid)), registry_root=w.reg)
    for cmd in ("ingest", "run"):                                       # the --shadow route is refused the same way
        assert FE.main(["--state", w.state, "--registry", w.reg, "--shadow", str(other), cmd]) == FE.EXIT_REFUSED
    assert capsys.readouterr().out.count("not the folder this study was locked on") == 2
    assert not os.path.exists(led)                                      # nothing was read and nothing written
    # arguments that resolve to the pinned folder are accepted, and so is the default
    rid = write_run(w.shadow, w.bars, D0)
    spellings = [str(w.shadow) + os.sep, os.path.join(str(w.shadow), "..", w.shadow.name)]
    if os.name == "nt":
        spellings.append(str(w.shadow).upper())
    assert FE.ingest(w.state, spellings[0], rid, now_fn=Clock(run_time_of(rid)),
                     registry_root=w.reg)["added"] == len(AVAILABLE)
    for spelled in spellings[1:] + [None]:
        assert FE.ingest(w.state, spelled, rid, now_fn=Clock(run_time_of(rid)), registry_root=w.reg)["added"] == 0


def test_a_lock_reads_only_its_draft_folder_and_resumes_only_on_its_pinned_folder(tmp_path, monkeypatch):
    bars = market()
    shadow, other = tmp_path / "shadow", tmp_path / "other"
    write_run(shadow, bars, D0 - timedelta(days=1))
    write_run(other, bars, D0 - timedelta(days=1))                     # an identical snapshot in another folder
    reg = make_registry(tmp_path)
    draft = FE.build_draft(reg, str(shadow), SPECIALISTS[:1])
    assert FE.same_dir(draft["data"]["source_dir"], str(shadow))
    dp, decp, state = str(tmp_path / "draft.json"), str(tmp_path / "decisions.json"), str(tmp_path / "study")
    open(dp, "wb").write(FE.json_bytes(draft))
    json.dump({"approved_by": "owner (test)", "approval_ref": "test", "approved_draft_sha256":
               sha256_bytes(open(dp, "rb").read()), "arms_approved": [a["arm_id"] for a in draft["arms"]]},
              open(decp, "w"))
    with pytest.raises(FE.I8Error, match="the draft was built from snapshot folder"):
        FE.lock(dp, decp, state, reg, str(other), now_fn=Clock(LOCK_T))
    assert not os.path.exists(os.path.join(state, "lock_intent.json"))
    # interrupt a lock after it pinned the warm-up and the intent
    def crash(self, manifest):
        raise RuntimeError("simulated crash")
    monkeypatch.setattr(XR.Registry, "register_protocol", crash)
    with pytest.raises(RuntimeError, match="simulated crash"):
        FE.lock(dp, decp, state, reg, str(shadow), now_fn=Clock(LOCK_T))
    monkeypatch.undo()
    ip = os.path.join(state, "lock_intent.json")
    written = open(ip, "rb").read()
    intent = json.loads(written)
    assert FE.same_dir(intent["shadow_dir"], str(shadow))
    reg_before = open(os.path.join(reg, "registry.jsonl"), "rb").read()
    # an intent pinned to another folder, or to none, is never completed from this one
    for forged in (dict(intent, shadow_dir=str(other)), {k: v for k, v in intent.items() if k != "shadow_dir"}):
        open(ip, "wb").write(FE.json_bytes(forged))
        with pytest.raises(FE.I8Error, match="pinned its warm-up from snapshot folder"):
            FE.lock(dp, decp, state, reg, str(shadow), now_fn=Clock(LOCK_T))
    open(ip, "wb").write(written)
    assert open(os.path.join(reg, "registry.jsonl"), "rb").read() == reg_before
    assert not os.path.exists(os.path.join(state, "study.json"))
    st = FE.lock(dp, decp, state, reg, str(shadow) + os.sep, now_fn=Clock(LOCK_T))   # same folder, other spelling
    assert st["shadow_dir"] == intent["shadow_dir"] == st["manifest"]["i8"]["shadow_dir"]


def test_missing_symbols_bars_stale_valuations_and_missed_allocations_are_recorded(tmp_path):
    w = build_world(tmp_path)
    eth_last, bnb_gap = (D0 + timedelta(days=5)).isoformat(), (D0 + timedelta(days=1)).isoformat()
    reports = []
    for k in range(10):
        rows = {s: (v if s != "ETHUSDT" else [x for x in v if x[0] <= eth_last]) for s, v in w.bars.items()}
        rid = write_run(w.shadow, rows, D0 + timedelta(days=k), omit=("LINKUSDT",) if k in (6, 7) else (),
                        skip_days={"BNBUSDT": {bnb_gap}})
        reports.append(FE.ingest(w.state, str(w.shadow), rid, now_fn=Clock(run_time_of(rid)), registry_root=w.reg))
    assert reports[1]["symbols_stale"] == ["BNBUSDT"] and "STALE_SYMBOL" in reports[1]["anomalies_added"]
    assert reports[2]["anomalies_added"] == ["MISSING_BAR"]             # BNB's day-1 bar never arrives
    assert reports[6]["symbols_missing"] == ["LINKUSDT"] and reports[7]["symbols_missing"] == ["LINKUSDT"]
    assert sorted(reports[6]["anomalies_added"]) == ["STALE_SYMBOL", "SYMBOL_MISSING"]
    assert reports[7]["anomalies_added"] == [] and reports[7]["symbols_stale"] == ["ETHUSDT"]   # visible, once
    assert reports[8]["anomalies_added"] == [] and reports[8]["added"] == 3 + len(AVAILABLE) - 2  # LINK catches up
    led = [json.loads(x) for x in open(os.path.join(w.state, "ledger.jsonl"), encoding="utf-8")]
    anomalies = sorted((e["code"], e["symbol"], e["day"]) for e in led if e["kind"] == "anomaly")
    assert anomalies == [("MISSING_BAR", "BNBUSDT", bnb_gap), ("STALE_SYMBOL", "BNBUSDT", "2026-11-14"),
                         ("STALE_SYMBOL", "ETHUSDT", eth_last), ("SYMBOL_MISSING", "LINKUSDT", eth_last)]
    led_bytes = open(os.path.join(w.state, "ledger.jsonl"), "rb").read()
    FE.ingest(w.state, str(w.shadow), now_fn=Clock(datetime(2026, 12, 31, tzinfo=timezone.utc)), registry_root=w.reg)
    assert open(os.path.join(w.state, "ledger.jsonl"), "rb").read() == led_bytes      # deduplicated: nothing new
    r = update(w)
    assert r["status"] == "ok" and r["evaluated_through"] == (D0 + timedelta(days=9)).isoformat()
    res = results_of(w)
    gaps = res["evidence"]["coins_with_missing_days"]
    assert sorted(gaps) == ["BNBUSDT", "ETHUSDT"] and gaps["BNBUSDT"]["missing_days"] == [bnb_gap]
    assert gaps["ETHUSDT"]["count"] == 4 and gaps["ETHUSDT"]["stale_at_end"] is True
    assert res["evidence"]["ledger_anomalies_by_code"] == {"MISSING_BAR": 1, "STALE_SYMBOL": 2, "SYMBOL_MISSING": 1}
    # the opening baseline purchase that could not be made: recorded, its share kept in cash, nothing re-weighted
    ew = res["arms"]["EW_HOLD"]
    assert [m["pair"] for m in ew["missed_allocations"]] == ["BNBUSDT"] and ew["missed_allocations"][0]["day"] == \
        bnb_gap
    assert ew["summary"]["missed_allocation_usdt"] == pytest.approx(500.0)
    assert sorted(p["pair"] for p in ew["positions_open"]) == sorted(set(MAIN6) - {"BNBUSDT"})
    assert all(p["qty"] * p["entry"] == pytest.approx(500.0) for p in ew["positions_open"])
    # holdings valued at a stale close: flagged per day, valuation unchanged (ETH kept at its last close)
    days_eth = {r_["day"] for r_ in ew["daily"] if "ETHUSDT" in r_["stale_valued"]}
    assert days_eth == {(D0 + timedelta(days=k)).isoformat() for k in range(6, 10)}
    assert ew["summary"]["stale_valued_position_days"] == 4 and ew["summary"]["stale_valued_coins"] == ["ETHUSDT"]
    eth_close = [x for x in w.bars["ETHUSDT"] if x[0] == eth_last][0][4]
    assert [p["mark"] for p in ew["positions_open"] if p["pair"] == "ETHUSDT"] == [eth_close]
    assert set(w.study["manifest"]["data_source"]["available_at_draft"]) == set(AVAILABLE)   # universe fixed
    # reproducible: the same ledger gives the same bytes, and the report shows every gap
    assert update(w)["status"] == "unchanged"
    v = FE.verify(w.state, w.reg)
    assert v["ok"] and v["latest_run_recomputed_identically"] is True
    assert any(x.startswith("SYMBOL_MISSING LINKUSDT") for x in v["warnings"])
    txt = open(os.path.join(w.state, "REPORT_LATEST.md"), encoding="utf-8").read()
    for s in ("MISSING_BAR 1", "SYMBOL_MISSING 1", "| ETHUSDT | 4 |", "EW_HOLD BNBUSDT 500.00 USDT",
              "FAILED-GATE / EXPERIMENTAL"):
        assert s in txt, s


# ---------------------------------------------------------------------------------------------- safety
FORBIDDEN_IMPORTS = {"socket", "requests", "urllib", "http", "ccxt", "websocket", "websockets", "aiohttp",
                     "core.trade_execution", "core.live_data", "core.paper_trader", "core.exchange", "freqtrade"}


def test_no_orders_no_network_no_promotion_and_live_trading_stays_locked():
    src = open(os.path.join(ROOT, "research", "forward_enrol.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    assert not {n for n in names for f in FORBIDDEN_IMPORTS if n == f or n.startswith(f + ".")}, names
    defs = {n.name.lower() for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assert not {d for d in defs if any(w in d for w in ("order", "promote", "live", "trade_exec", "credential"))}
    assert "LIVE_TRADING_LOCKED" not in src
    flag = re.search(r"^LIVE_TRADING_LOCKED\b[^=\n]*=\s*([^#\n]+)",
                     open(os.path.join(ROOT, "core", "trade_execution.py"), encoding="utf-8").read(), re.M)
    assert flag and flag.group(1).strip() == "True"
    with pytest.raises(FE.I8Error, match="under state/"):
        FE.Store(os.path.join(ROOT, "research"))
    assert "research/forward_enrol.py" in FE.IMPLEMENTATION and "research/shadow/FROZEN.json" in FE.IMPLEMENTATION


ALLOWED_IMPORTS = {"__future__", "argparse", "copy", "json", "math", "os", "sys", "datetime", "typing", "numpy",
                   "pandas", "core.research_engine.jobs", "core.risk_manager", "experiment_registry", "auto_explore",
                   "forward_shadow", "portfolio", "round1"}


def test_only_research_modules_are_imported_and_nothing_outside_the_tests_imports_this_one():
    """forward_enrol reaches auto_explore (and through it the statistics library), which no trading or live path
    may reach: so its own imports are fixed and nothing but the tests may import it."""
    tree = ast.parse(open(os.path.join(ROOT, "research", "forward_enrol.py"), encoding="utf-8").read())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    assert mods <= ALLOWED_IMPORTS, mods - ALLOWED_IMPORTS
    users = []
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            if fn.endswith(".py") and fn != "forward_enrol.py":
                src = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if re.search(r"^\s*(from|import)\s+(research\.)?forward_enrol\b|[\"']forward_enrol\.py[\"']", src,
                             re.M):
                    users.append(os.path.relpath(os.path.join(d, fn), ROOT))
    assert users == []
