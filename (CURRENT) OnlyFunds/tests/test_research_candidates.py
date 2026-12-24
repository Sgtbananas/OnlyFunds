"""RL3 synthetic-preparation slice: pre-registration, canonical hashing, dedupe and retests, restart, integrity,
synthetic-only eligibility and the declared trial population handed to RL2. Temporary folders only; subprocesses
load the network guard first."""
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone

import pytest

from core.research_engine import candidates as C
from core.research_engine import datasets as D
from core.research_engine import datasource as DS
from core.stats import dsr as SD

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NOW = datetime(2026, 11, 7, 12, tzinfo=timezone.utc)
DS_ID, DS4_ID = "synthetic.btc.noise.s7", "synthetic.btc.noise.s7.4h"

PRELUDE = textwrap.dedent(f"""
    import os, sys
    sys.path.insert(0, {APP!r})
    try:
        import of2_net_guard  # records and blocks external network, as in the parent test run
    except ImportError:
        import socket
        def _blocked(*a, **k):
            raise OSError("network blocked in candidate test subprocess")
        socket.socket.connect = _blocked
        socket.getaddrinfo = _blocked
""")


def spec(family="momentum_sign", params=None, dataset_id=DS_ID, purpose="development",
         rule="mean bar return over the dataset > 0", statement="momentum test candidate", **extra):
    defaults = {"momentum_sign": {"lookback": 20}, "mean_reversion_z": {"lookback": 20, "z_entry": 1.5},
                "breakout": {"lookback": 50}, "random_control": {"p_entry": 0.05, "seed": 1}}
    key = family.strip().lower() if isinstance(family, str) else family
    s = {"family": family, "params": params if params is not None else defaults.get(key, {"lookback": 20}),
         "dataset_id": dataset_id,
         "purpose": purpose, "decision_rule": rule, "statement": statement}
    s.update(extra)
    return s


FOUR = [spec(), spec("mean_reversion_z"), spec("breakout"), spec("random_control")]


@pytest.fixture
def root(tmp_path):
    r = str(tmp_path / "re")
    st = D.DatasetStore(r)
    s1 = DS.SyntheticSource("SYNBTC", "1h", seed=7)
    st.declare(DS_ID, s1, now=NOW)
    st.append_segment(DS_ID, s1, 0, 300, now=NOW)
    return r


@pytest.fixture
def reg(root):
    return C.CandidateRegister(root)


def _bytes(reg):
    return open(reg.path, "rb").read() if os.path.exists(reg.path) else b""


def _events(reg):
    return [json.loads(line) for line in _bytes(reg).decode().splitlines()]


def _finish(reg, tid, sharpe):
    tr = reg.start_trial(tid, now=NOW + timedelta(minutes=1))
    return reg.record_result(tid, sharpe, 300, tr["dataset_fingerprint"], now=NOW + timedelta(minutes=2))


# ============================================================================ pre-registration and recording
def test_a_batch_is_registered_before_execution_with_pinned_data(reg):
    trials = reg.register_batch("b1", FOUR, now=NOW)
    assert [t["trial_id"] for t in trials] == ["SYN-000001", "SYN-000002", "SYN-000003", "SYN-000004"]
    fp = D.DatasetStore(reg.engine_root).fingerprint(DS_ID)
    assert all(t["dataset_fingerprint"] == fp and t["interval"] == "1h" for t in trials)
    assert all(t["started_at"] is None and t["result"] is None for t in trials)
    assert [e["type"] for e in _events(reg)] == ["BATCH_REGISTERED"] + ["TRIAL_REGISTERED"] * 4
    assert reg.verify()["ok"]


def test_execution_order_is_enforced(reg):
    reg.register_batch("b1", FOUR, now=NOW)
    with pytest.raises(C.TrialStateError):
        reg.start_trial("SYN-000099", now=NOW)
    with pytest.raises(C.TrialStateError):
        reg.start_trial("SYN-000001", now=NOW - timedelta(seconds=1))  # before its registration
    fp = reg.trials()["SYN-000001"]["dataset_fingerprint"]
    with pytest.raises(C.TrialStateError):
        reg.record_result("SYN-000001", 0.01, 300, fp, now=NOW)  # never started
    reg.start_trial("SYN-000001", now=NOW)
    with pytest.raises(C.TrialStateError):
        reg.record_result("SYN-000001", 0.01, 300, "0" * 64, now=NOW)  # not the pre-registered data
    done = reg.record_result("SYN-000001", 0.01, 300, fp, now=NOW)
    assert done["result"]["sharpe_per_bar"] == 0.01
    with pytest.raises(C.TrialStateError):
        reg.record_result("SYN-000001", 0.02, 300, fp, now=NOW)  # results are never replaced
    with pytest.raises(C.TrialStateError):
        reg.start_trial("SYN-000001", now=NOW)  # finished trials cannot run again


def test_restarting_an_unfinished_trial_writes_nothing(reg):
    reg.register_batch("b1", FOUR, now=NOW)
    reg.start_trial("SYN-000002", now=NOW)
    before = _bytes(reg)
    again = C.CandidateRegister(reg.engine_root).start_trial("SYN-000002", now=NOW + timedelta(hours=1))
    assert _bytes(reg) == before and again["started_at"] == reg.trials()["SYN-000002"]["started_at"]


@pytest.mark.parametrize("sharpe,n_obs", [(float("nan"), 300), (float("inf"), 300), (True, 300), ("0.1", 300),
                                          (0.1, 2), (0.1, 300.0), (0.1, True)])
def test_invalid_results_are_refused(reg, sharpe, n_obs):
    reg.register_batch("b1", FOUR, now=NOW)
    tr = reg.start_trial("SYN-000001", now=NOW)
    with pytest.raises(C.CandidateError):
        reg.record_result("SYN-000001", sharpe, n_obs, tr["dataset_fingerprint"], now=NOW)


# ============================================================================ canonicalisation and hashing
@pytest.mark.parametrize("variant", [
    dict(params={"z_entry": 1.5, "lookback": 20}),                      # key order
    dict(params={"lookback": 20.0, "z_entry": 1.5}),                     # integer written as a float
    dict(params={"lookback": 20, "z_entry": 1.50}),
    dict(rule="  mean bar return   over the dataset > 0 "),            # whitespace
    dict(statement="a completely different wording of the statement"),  # statement is not hashed
])
def test_equivalent_specs_have_the_same_hash(variant):
    base = C.spec_hash(C.normalise_spec(spec("mean_reversion_z")))
    kw = dict(family="mean_reversion_z")
    kw.update(variant)
    assert C.spec_hash(C.normalise_spec(spec(**kw))) == base
    assert C.spec_hash(C.normalise_spec(spec(family=" Mean_Reversion_Z "))) == base


@pytest.mark.parametrize("change", [dict(params={"lookback": 21, "z_entry": 1.5}),
                                    dict(params={"lookback": 20, "z_entry": 1.6}),
                                    dict(dataset_id="synthetic.other"), dict(purpose="pipeline_test"),
                                    dict(rule="mean bar return over the dataset > 0.001")])
def test_any_testable_change_changes_the_hash(change):
    base = C.spec_hash(C.normalise_spec(spec("mean_reversion_z")))
    kw = dict(family="mean_reversion_z")
    kw.update(change)
    assert C.spec_hash(C.normalise_spec(spec(**kw))) != base


@pytest.mark.parametrize("bad", [
    dict(family="ml_magic"), dict(family=3), dict(params={}), dict(params={"lookback": 20, "extra": 1}),
    dict(params={"lookback": "20"}), dict(params={"lookback": 20.5}), dict(params={"lookback": 0}),
    dict(params={"lookback": 501}), dict(params={"lookback": True}), dict(params={"lookback": float("nan")}),
    dict(params=[20]), dict(rule=""), dict(rule="   "), dict(statement="x" * 1001), dict(retest_reason="short"),
    dict(dataset_id="real.btc"), dict(dataset_id=7), dict(purpose="backtest"),
])
def test_invalid_specs_are_refused(bad):
    with pytest.raises(C.CandidateError):
        C.normalise_spec(spec(**bad))


@pytest.mark.parametrize("bad", ["not a dict", {"family": "breakout"},
                                 dict(spec(), unexpected="field")])
def test_malformed_spec_objects_are_refused(bad):
    with pytest.raises(C.SpecInvalid):
        C.normalise_spec(bad)


@pytest.mark.parametrize("batch_id,specs", [("B1", FOUR), ("", FOUR), ("b/1", FOUR), ("b1", []),
                                            ("b1", [spec()] * 0 + [spec("breakout", params={"lookback": i})
                                                                   for i in range(2, 23)]), ("b1", "specs")])
def test_batch_shape_is_validated(reg, batch_id, specs):
    with pytest.raises(C.CandidateError):
        reg.register_batch(batch_id, specs, now=NOW)
    assert _bytes(reg) == b""


# ============================================================================ dedupe and retests
def test_a_duplicate_inside_a_batch_refuses_the_whole_batch(reg):
    with pytest.raises(C.DuplicateSpec):
        reg.register_batch("b1", [spec(), spec("breakout"), spec(statement="same spec, other words")], now=NOW)
    assert _bytes(reg) == b""


def test_a_repeat_needs_an_explicit_retest_reason(reg):
    reg.register_batch("b1", FOUR, now=NOW)
    before = _bytes(reg)
    with pytest.raises(C.DuplicateSpec) as e:
        reg.register_batch("b2", [spec("breakout", params={"lookback": 60}), spec(statement="reworded")], now=NOW)
    assert "SYN-000001" in str(e.value) and _bytes(reg) == before  # nothing from b2 was written
    trials = reg.register_batch("b2", [spec("breakout", params={"lookback": 60}),
                                       spec(retest_reason="re-run after fixing the synthetic cost model")], now=NOW)
    assert [t["trial_id"] for t in trials] == ["SYN-000005", "SYN-000006"]
    assert trials[0]["retest_of"] is None and trials[1]["retest_of"] == "SYN-000001"
    assert trials[1]["retest_reason"] == "re-run after fixing the synthetic cost model"


def test_a_retest_of_a_retest_links_to_the_original(reg):
    reg.register_batch("b1", [spec(), spec("breakout")], now=NOW)
    reg.register_batch("b2", [spec(retest_reason="second look with longer data")], now=NOW)
    t = reg.register_batch("b3", [spec(retest_reason="third look after a code fix")], now=NOW)
    assert t[0]["trial_id"] == "SYN-000004" and t[0]["retest_of"] == "SYN-000001"


def test_a_reason_on_a_new_spec_is_refused(reg):
    with pytest.raises(C.SpecInvalid):
        reg.register_batch("b1", [spec(retest_reason="this was never registered before")], now=NOW)
    assert _bytes(reg) == b""


# ============================================================================ restart and idempotency
def test_re_registering_the_same_batch_after_a_restart_writes_nothing(reg):
    first = reg.register_batch("b1", FOUR, now=NOW)
    before = _bytes(reg)
    again = C.CandidateRegister(reg.engine_root).register_batch("b1", [dict(s) for s in FOUR],
                                                                now=NOW + timedelta(days=1))
    assert [t["trial_id"] for t in again] == [t["trial_id"] for t in first] and _bytes(reg) == before


def test_a_batch_id_cannot_be_reused_for_different_specs(reg):
    reg.register_batch("b1", FOUR, now=NOW)
    before = _bytes(reg)
    with pytest.raises(C.BatchConflict):
        reg.register_batch("b1", FOUR[:3], now=NOW)
    assert _bytes(reg) == before


def test_state_survives_a_restart_and_work_resumes(reg):
    reg.register_batch("b1", FOUR, now=NOW)
    reg.start_trial("SYN-000003", now=NOW)
    state = reg.trials()
    fresh = C.CandidateRegister(reg.engine_root)
    assert fresh.trials() == state
    fresh.start_trial("SYN-000003", now=NOW)  # resume
    done = fresh.record_result("SYN-000003", 0.02, 300, state["SYN-000003"]["dataset_fingerprint"], now=NOW)
    assert done["result"] is not None and C.CandidateRegister(reg.engine_root).verify()["ok"]


def test_a_refusal_part_way_through_a_batch_writes_nothing(reg):
    with pytest.raises(C.NotSynthetic):
        reg.register_batch("b1", [spec(), spec("breakout"), spec(dataset_id="synthetic.missing")], now=NOW)
    assert _bytes(reg) == b""


def _run(code):
    return subprocess.Popen([sys.executable, "-c", PRELUDE + textwrap.dedent(code)], cwd=APP, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def test_concurrent_registrations_are_serialised(root):
    same = f"""
        import json
        from core.research_engine import candidates as C
        from tests.test_research_candidates import FOUR
        t = C.CandidateRegister({root!r}).register_batch("shared", FOUR)
        print(json.dumps([x["trial_id"] for x in t]))
    """
    procs = [_run(same) for _ in range(3)]
    distinct = [_run(f"""
        import json
        from core.research_engine import candidates as C
        from tests.test_research_candidates import spec
        t = C.CandidateRegister({root!r}).register_batch("own{i}", [spec("breakout", params={{"lookback": {100 + i}}})])
        print(json.dumps([x["trial_id"] for x in t]))
    """) for i in range(3)]
    outs = []
    for p in procs + distinct:
        out, err = p.communicate(timeout=180)
        assert p.returncode == 0, err
        outs.append(json.loads(out))
    assert all(o == outs[0] for o in outs[:3])
    reg = C.CandidateRegister(root)
    assert sorted(reg.trials()) == [f"SYN-{i:06d}" for i in range(1, 8)] and reg.verify()["ok"]
    assert sum(1 for e in _events(reg) if e["type"] == "BATCH_REGISTERED") == 4


# ============================================================================ integrity
def _lines(reg):
    return _bytes(reg).splitlines(keepends=True)


def _write(reg, lines):
    open(reg.path, "wb").write(b"".join(lines))


def _edit_param(reg):
    lines = _lines(reg)
    lines[1] = lines[1].replace(b'"lookback":20', b'"lookback":21')
    _write(reg, lines)


def _delete_line(reg):
    lines = _lines(reg)
    del lines[2]
    _write(reg, lines)


def _torn(reg):
    data = _bytes(reg)  # read before opening for writing (which truncates)
    open(reg.path, "wb").write(data[:-15])


def _garbage(reg):
    open(reg.path, "ab").write(b"{oops\n")


def _swap(reg):
    lines = _lines(reg)
    lines[2], lines[3] = lines[3], lines[2]
    _write(reg, lines)


def _rechain(reg, mutate):
    """Rewrite the chain consistently after a mutation, so only the replay checks can catch it."""
    events = [json.loads(l) for l in _lines(reg)]
    mutate(events)
    prev, out = C.GENESIS, []
    for e in events:
        e["prev_sha256"] = prev
        line = C.canonical(e)
        prev = C.digest_line(line)
        out.append((line + "\n").encode())
    _write(reg, out)


def _rechained_spec_edit(reg):
    _rechain(reg, lambda ev: ev[1]["spec"]["params"].update(lookback=99))


def _rechained_duplicate_id(reg):
    _rechain(reg, lambda ev: ev[2].update(trial_id="SYN-000001"))


def _rechained_dropped_retest_link(reg):
    def m(ev):
        dup = json.loads(json.dumps(ev[1]))
        dup.update(seq=len(ev) + 2, trial_id="SYN-000005", batch_id="bx")
        ev.append({"seq": len(ev) + 1, "time": ev[0]["time"], "type": "BATCH_REGISTERED", "batch_id": "bx",
                   "content_hash": "x", "trial_ids": ["SYN-000005"]})
        ev.append(dup)  # same spec hash as SYN-000001 but no retest_of
    _rechain(reg, m)


TAMPERS = [_edit_param, _delete_line, _torn, _garbage, _swap, _rechained_spec_edit, _rechained_duplicate_id,
           _rechained_dropped_retest_link]


@pytest.mark.parametrize("tamper", TAMPERS, ids=[t.__name__[1:] for t in TAMPERS])
def test_any_change_to_the_register_is_detected_and_everything_refuses(reg, tamper):
    reg.register_batch("b1", FOUR, now=NOW)
    tamper(reg)
    v = reg.verify()
    assert not v["ok"] and v["problems"]
    for call in (lambda: reg.register_batch("b2", [spec("breakout", params={"lookback": 77})], now=NOW),
                 lambda: reg.start_trial("SYN-000001", now=NOW), lambda: reg.population_kwargs("p"),
                 lambda: reg.trials()):
        with pytest.raises(C.RegisterIntegrityError):
            call()


# ============================================================================ synthetic-only eligibility
@pytest.mark.parametrize("purpose", [D.CONFIRMATORY_EVIDENCE, D.PROFITABILITY_CLAIM])
def test_evidence_and_claim_purposes_are_refused(reg, purpose):
    with pytest.raises(C.NotSynthetic) as e:
        reg.register_batch("b1", [spec(purpose=purpose)], now=NOW)
    assert "INELIGIBLE" in str(e.value) and _bytes(reg) == b""


def test_only_existing_intact_synthetic_datasets_with_data_are_accepted(root):
    st = D.DatasetStore(root)
    st.declare("synthetic.empty", DS.SyntheticSource("SYNEMP", "1h", seed=1), now=NOW)
    reg = C.CandidateRegister(root)
    for ds_id in ("synthetic.missing", "synthetic.empty"):
        with pytest.raises(C.NotSynthetic):
            reg.register_batch("b1", [spec(dataset_id=ds_id)], now=NOW)
    seg = os.path.join(st.dir, DS_ID, "seg-000001.csv")
    os.chmod(seg, 0o666)
    open(seg, "ab").write(b"1,2,3,4,5,6\n")  # dataset tampered
    with pytest.raises(C.NotSynthetic):
        reg.register_batch("b1", [spec()], now=NOW)
    assert _bytes(reg) == b""


def test_every_trial_and_result_is_marked_ineligible(reg):
    trials = reg.register_batch("b1", FOUR, now=NOW)
    assert all(t["confirmatory_eligible"] is False and t["claims_eligible"] is False and
               t["evidence"] == D.SYNTHETIC_EVIDENCE for t in trials)
    r = _finish(reg, "SYN-000001", 0.01)["result"]
    assert r["confirmatory_eligible"] is False and r["claims_eligible"] is False and "INELIGIBLE" in r["evidence"]


def test_the_pinned_fingerprint_fixes_the_data_a_trial_may_use(reg):
    t = reg.register_batch("b1", FOUR, now=NOW)[0]
    st = D.DatasetStore(reg.engine_root)
    assert st.load(DS_ID, "development", expect_fingerprint=t["dataset_fingerprint"]).segments == 1
    st.append_segment(DS_ID, DS.SyntheticSource("SYNBTC", "1h", seed=7), 300, 50, now=NOW)  # new data arrives
    with pytest.raises(D.FingerprintMismatch):
        st.load(DS_ID, "development", expect_fingerprint=t["dataset_fingerprint"])
    reg.start_trial(t["trial_id"], now=NOW)
    with pytest.raises(C.TrialStateError):
        reg.record_result(t["trial_id"], 0.01, 350, st.fingerprint(DS_ID), now=NOW)


# ============================================================================ the declared population for RL2
def test_the_population_counts_every_registered_trial_including_retests(reg):
    reg.register_batch("b1", FOUR, now=NOW)
    reg.register_batch("b2", [spec(retest_reason="repeat with a corrected synthetic fee model")], now=NOW)
    sharpes = {"SYN-000001": 0.03, "SYN-000002": -0.01, "SYN-000003": 0.005, "SYN-000004": -0.02,
               "SYN-000005": 0.025}
    for tid, sr in list(sharpes.items())[:4]:
        _finish(reg, tid, sr)
    with pytest.raises(C.PopulationIncomplete) as e:
        reg.population_kwargs("synthetic pipeline population")
    assert "SYN-000005" in str(e.value)
    _finish(reg, "SYN-000005", sharpes["SYN-000005"])
    kw = reg.population_kwargs("synthetic pipeline population")
    assert kw["declared_n"] == 5 and kw["sharpe_by_trial"] == sharpes and kw["periods_per_year"] == 8760
    assert "retests included" in kw["source"] and "not evidence" in kw["source"]
    pop = SD.TrialPopulation(**kw)  # RL2 accepts it as a consistent population
    m = SD.SharpeMoments(300, 0.03, 0.0, 3.0)
    res = SD.deflated_sharpe(pop, "SYN-000001", m)
    assert res.n_trials == 5 and res.population_fingerprint == pop.fingerprint
    with pytest.raises(SD.PopulationMismatch):  # dropping a trial is not possible downstream either
        SD.TrialPopulation(**dict(kw, sharpe_by_trial={k: v for k, v in sharpes.items() if k != "SYN-000004"}))


def test_a_population_needs_one_interval_and_at_least_two_trials(root):
    st = D.DatasetStore(root)
    s4 = DS.SyntheticSource("SYNBTC", "4h", seed=7)
    st.declare(DS4_ID, s4, now=NOW)
    st.append_segment(DS4_ID, s4, 0, 100, now=NOW)
    reg = C.CandidateRegister(root)
    reg.register_batch("b1", [spec()], now=NOW)
    _finish(reg, "SYN-000001", 0.01)
    with pytest.raises(C.PopulationIncomplete):
        reg.population_kwargs("p")  # one trial
    reg.register_batch("b2", [spec(dataset_id=DS4_ID)], now=NOW)
    _finish(reg, "SYN-000002", 0.02)
    with pytest.raises(C.PopulationIncomplete) as e:
        reg.population_kwargs("p")
    assert "intervals" in str(e.value)


# ============================================================================ isolation
def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_the_main_hypothesis_register_is_untouched(reg):
    files = [os.path.join(APP, "research", "hypotheses.py"), os.path.join(APP, "research", "registry",
                                                                           "hypotheses.jsonl")]
    before = [_sha(f) for f in files]
    reg.register_batch("b1", FOUR, now=NOW)
    _finish(reg, "SYN-000001", 0.01)
    assert [_sha(f) for f in files] == before
    assert reg.path.startswith(os.path.join(reg.engine_root, "candidates"))
    assert not any(t.startswith("H") for t in reg.trials())


def test_the_engine_writes_only_inside_its_root(tmp_path):
    root = tmp_path / "work" / "re"
    os.makedirs(root.parent)
    (root.parent / "other.txt").write_text("x")
    st = D.DatasetStore(str(root))
    s1 = DS.SyntheticSource("SYNBTC", "1h", seed=7)
    st.declare(DS_ID, s1, now=NOW)
    st.append_segment(DS_ID, s1, 0, 100, now=NOW)
    before = {p: _sha(os.path.join(d, p)) for d, _, fs in os.walk(str(tmp_path)) for p in fs}
    reg = C.CandidateRegister(str(root))
    reg.register_batch("b1", FOUR, now=NOW)
    changed = sorted(os.path.relpath(os.path.join(d, f), str(tmp_path)) for d, _, fs in os.walk(str(tmp_path))
                     for f in fs if f not in before or before[f] != _sha(os.path.join(d, f)))
    assert changed and all(c.startswith(os.path.join("work", "re", "candidates") + os.sep) for c in changed)


def test_default_location_is_under_research_engine_state(monkeypatch, tmp_path):
    monkeypatch.setenv("OF2_STATE_DIR", str(tmp_path / "st"))
    assert C.CandidateRegister().path == os.path.join(str(tmp_path / "st"), "research_engine", "candidates",
                                                      "register.jsonl")
    assert not (tmp_path / "st").exists()


def test_no_generator_and_no_forbidden_imports():
    assert not [n for n in dir(C) if "generat" in n.lower()]
    assert len(C.FAMILIES) == 4
    p = subprocess.run([sys.executable, "-c", PRELUDE + textwrap.dedent("""
        import json
        before = set(sys.modules)
        from core.research_engine import candidates
        print(json.dumps(sorted(set(sys.modules) - before)))
    """)], cwd=APP, capture_output=True, text=True, timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert p.returncode == 0, p.stderr
    loaded = set(json.loads(p.stdout))
    bad = [m for m in loaded if m.startswith(("core.stats", "core.paper_trader", "core.trade_execution",
                                              "core.safety", "core.coinex", "core.core_data", "core.history",
                                              "core.venues", "requests", "urllib3", "http.client", "openai",
                                              "anthropic")) or m in ("main", "run_paper")]
    assert bad == []


def test_live_trading_is_still_locked():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
