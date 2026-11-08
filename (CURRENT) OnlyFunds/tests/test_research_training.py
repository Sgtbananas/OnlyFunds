"""RL4a synthetic train / evaluate / report: CLI cycle, evidence on planted and noise worlds, determinism,
resume and deduplication, leakage and failure rejection, costs and baseline, research-only outputs, isolation.
Temporary folders only; subprocesses load the network guard first."""
import hashlib
import json
import os
import re
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from core import research_training as T
from core.research_engine import candidates as C
from core.research_engine import datasets as D
from core.research_engine import datasource as DS
from core.research_engine import jobs as J
from core.research_engine import orchestrator as O
from core.research_engine import report as R

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NOW = datetime(2026, 11, 7, 12, tzinfo=timezone.utc)
BARS = 1500

PRELUDE = textwrap.dedent(f"""
    import os, sys
    sys.path.insert(0, {APP!r})
    try:
        import of2_net_guard  # records and blocks external network, as in the parent test run
    except ImportError:
        import socket
        def _blocked(*a, **k):
            raise OSError("network blocked in training test subprocess")
        socket.socket.connect = _blocked
        socket.getaddrinfo = _blocked
""")


def clock(start=NOW):
    t = [start]

    def now():
        t[0] += timedelta(seconds=1)
        return t[0]
    return now


def run(root, world="planted", seed=7, bars=BARS, **kw):
    return T.run_cycle(str(root), world, seed, bars, now_fn=clock(), **kw)


def evaluation(root, world="planted", seed=7, bars=BARS):
    _, batch = T.names(world, seed, bars)
    return json.load(open(os.path.join(str(root), "training", batch, "evaluation.json"), encoding="utf-8"))


def _tree(path):
    out = {}
    for d, _, files in os.walk(str(path)):
        for fn in files:
            if not fn.endswith(".lock"):
                with open(os.path.join(d, fn), "rb") as f:
                    out[os.path.relpath(os.path.join(d, fn), str(path))] = hashlib.sha256(f.read()).hexdigest()
    return out


def _py(code, timeout=300):
    return subprocess.run([sys.executable, "-c", PRELUDE + textwrap.dedent(code)], cwd=APP, capture_output=True,
                          text=True, timeout=timeout, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def labels(ev):
    return {t: r["label"] for t, r in ev["trials"].items()}


# ============================================================================ the CLI cycle and its evidence
def test_a_clean_cli_cycle_finds_the_planted_signal_and_only_that(tmp_path):
    root = tmp_path / "re"
    p = _py(f"""
        import runpy
        sys.argv = ["research_training", "--state-dir", {str(root)!r}, "run-cycle", "--world", "planted",
                    "--seed", "7", "--bars", "3000"]
        runpy.run_module("core.research_training", run_name="__main__")
    """)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    assert out["cycle_status"] == "COMPLETED" and out["evaluation_status"] == "EVALUATED" and out["research_only"]
    ev = evaluation(root, bars=3000)
    assert labels(ev) == {"SYN-000001": "SYNTHETIC_SIGNAL_DETECTED", "SYN-000002": "NO_SYNTHETIC_SIGNAL",
                          "SYN-000003": "NO_SYNTHETIC_SIGNAL", "SYN-000004": "NO_SYNTHETIC_SIGNAL",
                          "SYN-000005": "NO_SYNTHETIC_SIGNAL"}
    hit = ev["trials"]["SYN-000001"]
    assert hit["family"] == "momentum_sign" and hit["params"] == {"lookback": 1} and hit["fitted"]["direction"] == 1
    assert hit["holm_adjusted_p"] <= 0.05 and hit["dsr"]["dsr"] >= 0.95 and hit["bootstrap_diff"]["ci_low"] > 0
    assert ev["population"]["n_trials"] == 5 and ev["holm"]["family_size"] == 5
    st = _py(f"""
        import runpy
        sys.argv = ["research_training", "--state-dir", {str(root)!r}, "status", "--bars", "3000"]
        runpy.run_module("core.research_training", run_name="__main__")
    """)
    assert st.returncode == 0 and json.loads(st.stdout)["evaluation"]["labels"]["SYN-000001"] == \
        "SYNTHETIC_SIGNAL_DETECTED"
    rep = json.load(open(root / "reports" / json.load(open(root / "reports" / "LATEST.json"))["report"]))
    assert rep["scope"] == R.HANDLER_SCOPE.format(kinds=T.JOB_KIND) and "no-op" not in rep["scope"]


def test_a_short_sample_is_not_enough_even_for_the_planted_signal(tmp_path):
    """Power limitation, recorded rather than tuned: with 1,500 bars (550 held out) the planted signal passes the
    bootstrap and Holm checks but not the predeclared DSR bar; with 2,000 bars it passes everything."""
    run(tmp_path / "short", bars=1500)
    short = evaluation(tmp_path / "short", bars=1500)["trials"]["SYN-000001"]
    assert short["label"] == "NO_SYNTHETIC_SIGNAL" and short["holm_adjusted_p"] <= 0.05
    assert short["bootstrap_diff"]["ci_low"] > 0 and short["dsr"]["dsr"] < 0.95
    assert [r for r in short["reasons"] if "DSR" in r] == short["reasons"]
    run(tmp_path / "long", bars=2000)
    assert evaluation(tmp_path / "long", bars=2000)["trials"]["SYN-000001"]["label"] == "SYNTHETIC_SIGNAL_DETECTED"


def test_the_noise_world_detects_nothing(tmp_path):
    out = run(tmp_path / "re", world="noise", bars=3000)
    assert out["evaluation_status"] == "EVALUATED"
    assert set(labels(evaluation(tmp_path / "re", "noise", bars=3000)).values()) == {"NO_SYNTHETIC_SIGNAL"}


def test_outputs_are_research_only_and_ineligible(tmp_path):
    run(tmp_path / "re")
    ev = evaluation(tmp_path / "re")
    assert ev["research_only"] is True and ev["eligible_for_profitability_claims"] is False
    assert ev["eligible_for_promotion"] is False and ev["confirmatory_eligible"] is False
    assert "SYNTHETIC" in ev["evidence"] and "Ineligible" in ev["evidence"]
    _, batch = T.names("planted", 7, BARS)
    d = tmp_path / "re" / "training" / batch
    for f in os.listdir(d):
        if f.endswith(".outcome.json"):
            o = json.load(open(d / f))
            assert o["research_only"] and not o["eligible_for_profitability_claims"] and not o["eligible_for_promotion"]
    md = open(d / "evaluation.md", encoding="utf-8").read().lower()
    assert "ineligible" in md and "nothing here is a strategy result" in md
    for word in ("profitable", "recommend", "promote to", "go live"):
        assert word not in md


def test_the_cumulative_population_spans_batches(tmp_path):
    root = tmp_path / "re"
    run(root, world="noise")
    run(root, world="planted")
    ev = evaluation(root)
    assert ev["population"]["n_trials"] == 10 and ev["holm"]["family_size"] == 5
    assert ev["sensitivity_note"] and "other batches" in ev["sensitivity_note"]


# ============================================================================ determinism
def test_the_cycle_is_reproducible_byte_for_byte(tmp_path):
    run(tmp_path / "a")
    run(tmp_path / "b")
    _, batch = T.names("planted", 7, BARS)
    ta = _tree(tmp_path / "a" / "training" / batch)
    tb = _tree(tmp_path / "b" / "training" / batch)
    assert ta == tb and len(ta) == 7  # 5 outcomes + evaluation.json + evaluation.md
    run(tmp_path / "c", seed=8)
    assert evaluation(tmp_path / "c", seed=8)["trials"]["SYN-000001"]["test"] != \
        evaluation(tmp_path / "a")["trials"]["SYN-000001"]["test"]


def test_a_rerun_creates_and_runs_nothing(tmp_path):
    root = tmp_path / "re"
    run(root)
    reg_before = open(root / "candidates" / "register.jsonl", "rb").read()
    training_before = _tree(root / "training")
    again = run(root)
    assert again["evaluation_status"] == "EXISTS"
    assert open(root / "candidates" / "register.jsonl", "rb").read() == reg_before
    assert _tree(root / "training") == training_before
    jobs = J.JobStore(str(root)).verify()["jobs"]
    assert len(jobs) == 5 and all(j["state"] == "SUCCEEDED" and j["attempts"] == 1 for j in jobs.values())


# ============================================================================ resume and deduplication
def _crash_run(root, patch):
    return _py(f"""
        from datetime import datetime, timedelta, timezone
        from core import research_training as T
        from core.research_engine import candidates as C
        {patch}
        T.run_cycle({str(root)!r}, "planted", 7, {BARS})
    """)


def test_a_crash_before_the_outcome_is_written_resumes_without_duplicates(tmp_path):
    root = tmp_path / "re"
    p = _crash_run(root, "T.train_and_evaluate = lambda *a, **k: os._exit(7)")
    assert p.returncode == 7, p.stderr
    out = T.run_cycle(str(root), "planted", 7, BARS)
    assert out["evaluation_status"] == "EVALUATED"
    reg = C.CandidateRegister(str(root))
    events = [json.loads(l) for l in open(reg.path, encoding="utf-8")]
    assert sum(e["type"] == "TRIAL_STARTED" for e in events) == 5
    assert sum(e["type"] == "TRIAL_RESULT" for e in events) == 5
    assert sum(e["type"] == "BATCH_REGISTERED" for e in events) == 1


def test_a_crash_after_the_result_is_recorded_does_not_record_it_twice(tmp_path):
    root = tmp_path / "re"
    p = _crash_run(root, textwrap.dedent("""
        real = C.CandidateRegister.record_result
        def record_then_die(self, *a, **k):
            real(self, *a, **k)
            os._exit(8)
        C.CandidateRegister.record_result = record_then_die
    """).replace("\n", "\n        "))
    assert p.returncode == 8, p.stderr
    out = T.run_cycle(str(root), "planted", 7, BARS)
    assert out["evaluation_status"] == "EVALUATED"
    events = [json.loads(l) for l in open(root / "candidates" / "register.jsonl", encoding="utf-8")]
    assert sum(e["type"] == "TRIAL_RESULT" for e in events) == 5
    fresh = tmp_path / "fresh"
    run(fresh)
    strip = lambda ev: {t: {k: v for k, v in r.items() if k != "outcome_sha256"} for t, r in ev["trials"].items()}
    # same statistics as an uninterrupted run (hashes differ only because the crashed run used the real clock,
    # which is part of the dataset declaration and so of every fingerprint)
    assert strip(evaluation(root)) == strip(evaluation(fresh))


def test_a_tampered_outcome_halts_the_engine_instead_of_being_used(tmp_path):
    root = tmp_path / "re"
    p = _crash_run(root, textwrap.dedent("""
        real = C.CandidateRegister.record_result
        C.CandidateRegister.record_result = lambda self, *a, **k: os._exit(9)  # outcome written, nothing recorded
    """).replace("\n", "\n        "))
    assert p.returncode == 9, p.stderr
    _, batch = T.names("planted", 7, BARS)
    f = root / "training" / batch / "SYN-000001.outcome.json"
    os.chmod(f, 0o666)
    f.write_bytes(f.read_bytes().replace(b'"direction":1', b'"direction":-1'))
    out = T.run_cycle(str(root), "planted", 7, BARS)
    assert out["cycle_status"] == "HALTED_INTEGRITY" and O.halt_state(str(root)) is not None
    assert not os.path.exists(root / "training" / batch / "evaluation.json")


def test_read_outcome_rejects_any_change(tmp_path):
    root = tmp_path / "re"
    run(root)
    _, batch = T.names("planted", 7, BARS)
    f = root / "training" / batch / "SYN-000002.outcome.json"
    T.read_outcome(str(f), "SYN-000002")
    data = f.read_bytes()
    for bad in (data.replace(b'"strategy":[', b'"strategy":[0.5,', 1), data[:-40] + b"\n", b"{}"):
        os.chmod(f, 0o666)
        f.write_bytes(bad)
        with pytest.raises(J.IntegrityError):
            T.read_outcome(str(f), "SYN-000002")
    with pytest.raises(J.IntegrityError):
        f.write_bytes(data)
        T.read_outcome(str(f), "SYN-000003")  # right file, wrong trial


# ============================================================================ leakage and failure rejection
def _series(world="planted", bars=1500, seed=7):
    src = DS.SyntheticSource("SYNRLA", "1h", seed=seed, world=world, beta=0.004)
    rows = src.bars(0, bars)
    return np.array([r["close"] for r in rows]), np.array([r["created_at"] for r in rows])


SPEC = {"family": "momentum_sign", "params": {"lookback": 1}}


def test_held_out_prices_cannot_influence_preprocessing_or_fitting():
    close, ms = _series()
    a = T.train_and_evaluate(SPEC, close, ms)
    perturbed = close.copy()
    start = a["split"]["n_train"]
    perturbed[start:] *= np.exp(np.random.default_rng(3).normal(0, 0.05, perturbed.size - start).cumsum())
    b = T.train_and_evaluate(SPEC, perturbed, ms)
    assert a["preprocessing"] == b["preprocessing"] and a["fitted"] == b["fitted"]
    assert a["test"] != b["test"]


def test_the_fit_only_ever_sees_training_rows():
    close, ms = _series()
    seen = {}

    def spy(view, threshold, grid, cost):
        seen.update(rows=view.z.size, labels=view.next_ret.size, last=view.last_index)
        assert not any(isinstance(v, T.HeldOut) for v in vars(view).values())
        return T.fit_direction(view, threshold, grid, cost)

    out = T.train_and_evaluate(SPEC, close, ms, fit_fn=spy)
    n_train = out["split"]["n_train"]
    assert seen == {"rows": n_train - 1, "labels": n_train - 1, "last": n_train - 1}
    assert out["split"]["test_start"] == n_train + T.CONFIG["embargo_bars"]
    assert out["split"]["train_last_ms"] < out["split"]["test_first_ms"]


def test_held_out_data_cannot_be_read_before_training_finishes():
    h = T.HeldOut(z=np.arange(5.0))
    with pytest.raises(T.LeakageError):
        h.get("z")
    h.unseal()
    assert h.get("z").tolist() == [0, 1, 2, 3, 4]


def test_a_feature_that_looks_ahead_is_rejected():
    close, ms = _series()

    def peeking(close, params):
        f = np.full(close.size, np.nan)
        f[:-1] = close[1:] / close[:-1] - 1  # tomorrow's return
        return f
    with pytest.raises(T.LeakageError) as e:
        T.train_and_evaluate(SPEC, close, ms, features={"momentum_sign": peeking})
    assert "future" in str(e.value)


@pytest.mark.parametrize("family,params", [("momentum_sign", {"lookback": 1}), ("momentum_sign", {"lookback": 24}),
                                           ("mean_reversion_z", {"lookback": 20, "z_entry": 1.5}),
                                           ("breakout", {"lookback": 48})])
def test_the_real_features_pass_the_causality_check(family, params):
    close, _ = _series(bars=800)
    T.check_causal(T.FEATURES[family], close, params, [100, 333, 500, 798])


def test_preprocessing_that_does_not_come_from_training_rows_is_rejected():
    close, ms = _series()

    def leaky(feature_train):
        good = T.fit_preprocessing(feature_train)
        return dict(good, mean=good["mean"] + 1e-6)  # e.g. statistics that included held-out rows
    with pytest.raises(T.LeakageError) as e:
        T.train_and_evaluate(SPEC, close, ms, preprocess_fn=leaky)
    assert "training rows" in str(e.value)


@pytest.mark.parametrize("change,kind", [(dict(train_fraction=1.0), "INVALID_SPLIT"),
                                         (dict(train_fraction=0.0), "INVALID_SPLIT"),
                                         (dict(embargo_bars=0), "INVALID_SPLIT"),
                                         (dict(min_test_bars=10_000), "INSUFFICIENT_DATA"),
                                         (dict(min_train_bars=10_000), "INSUFFICIENT_DATA")])
def test_invalid_splits_and_short_data_are_rejected(change, kind):
    close, ms = _series()
    with pytest.raises(T.Rejected) as e:
        T.train_and_evaluate(SPEC, close, ms, config=dict(T.CONFIG, **change))
    assert e.value.kind == kind


def test_a_leaky_trial_makes_the_batch_incomplete_and_records_no_result(tmp_path):
    def peeking(close, params):
        f = np.full(close.size, np.nan)
        f[:-1] = close[1:] / close[:-1] - 1
        return f
    root = tmp_path / "re"
    out = run(root, features=dict(T.FEATURES, momentum_sign=peeking))
    assert out["evaluation_status"] == "INCOMPLETE_REJECTED_TRIALS"
    ev = evaluation(root)
    assert set(ev["rejected"]) == {"SYN-000001", "SYN-000002"}
    assert all(r["kind"] == "LEAKAGE" for r in ev["rejected"].values()) and "trials" not in ev
    trials = C.CandidateRegister(str(root)).trials()
    assert trials["SYN-000001"]["result"] is None and trials["SYN-000003"]["result"] is not None


def test_too_little_data_is_rejected_for_every_trial(tmp_path):
    out = run(tmp_path / "re", bars=600)
    assert out["evaluation_status"] == "INCOMPLETE_REJECTED_TRIALS"
    ev = evaluation(tmp_path / "re", bars=600)
    assert {r["kind"] for r in ev["rejected"].values()} == {"INSUFFICIENT_DATA"} and len(ev["rejected"]) == 5


def test_data_that_changed_after_registration_is_rejected(tmp_path):
    root = str(tmp_path / "re")
    dataset_id, batch_id, trial_ids = T.prepare(root, "planted", 7, BARS, now=NOW)
    src = DS.SyntheticSource("SYNRLA", "1h", seed=7, world="planted", sigma=0.01, beta=0.004, spread=0.004)
    D.DatasetStore(root).append_segment(dataset_id, src, BARS, 100, now=NOW)  # new bars after registration
    plan = [{"kind": T.JOB_KIND, "params": {"trial_id": t}, "key": f"{batch_id}:{t}"} for t in trial_ids]
    O.Orchestrator(root, handlers={T.JOB_KIND: T.make_handler(root)}, now_fn=clock()).run_cycle(plan)
    ev = T.evaluate_batch(root, batch_id)["evaluation"]
    assert ev["status"] == "INCOMPLETE_REJECTED_TRIALS"
    assert {r["kind"] for r in ev["rejected"].values()} == {"FingerprintMismatch"}


# ============================================================================ costs and baseline
def test_costs_apply_on_every_change_and_the_final_exit():
    pos = np.array([0, 1, 1, 0, 1, 1.0])
    rets = np.array([0.01, 0.02, -0.01, 0.03, 0.01, 0.0])
    net = T._net(pos, rets, 0.001)
    expected = pos * rets - 0.001 * np.array([0, 1, 0, 1, 1, 0])
    expected[-1] -= 0.001
    assert np.allclose(net, expected)
    base = T._net(np.ones(4), np.array([0.01, 0.0, -0.02, 0.01]), 0.002)
    assert np.isclose(base.sum(), 0.0 - 0.004)  # entry and exit cost


def test_costs_reduce_held_out_returns_and_the_baseline_is_predeclared():
    close, ms = _series()
    paid = T.train_and_evaluate(SPEC, close, ms)
    free = T.train_and_evaluate(SPEC, close, ms, config=dict(T.CONFIG, cost_per_side=0.0))
    assert free["test"]["mean_net"] > paid["test"]["mean_net"] and paid["test"]["position_changes"] > 100
    assert "buy_and_hold" in T.CONFIG["baseline"]
    assert T.config_hash(T.CONFIG) == T.config_hash(dict(T.CONFIG))
    assert T.config_hash(dict(T.CONFIG, cost_per_side=0.0)) != T.config_hash(T.CONFIG)


def test_the_random_control_is_not_fitted():
    close, ms = _series()
    out = T.train_and_evaluate({"family": "random_control", "params": {"p_entry": 0.05, "seed": 1}}, close, ms)
    assert out["fitted"]["direction"] is None and out["preprocessing"] is None
    assert 0.02 < out["test"]["exposure"] < 0.08


# ============================================================================ wiring and isolation
def test_rl0_noop_reports_keep_their_statement():
    assert R.scope_for({"a": {"kind": "NOOP"}}) == R.SCOPE_STATEMENT
    assert R.scope_for({}) == R.SCOPE_STATEMENT
    assert R.scope_for({"a": {"kind": "NOOP"}, "b": {"kind": T.JOB_KIND}}) == \
        R.HANDLER_SCOPE.format(kinds=f"NOOP, {T.JOB_KIND}")


def test_the_engine_writes_only_inside_its_root(tmp_path):
    root = tmp_path / "work" / "re"
    os.makedirs(root.parent)
    (root.parent / "other.txt").write_text("x")
    before = _tree(tmp_path)
    run(root)
    after = _tree(tmp_path)
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    assert changed and all(k.startswith(os.path.join("work", "re") + os.sep) for k in changed)


def test_nothing_outside_tests_imports_the_training_module_and_it_loads_no_live_code():
    importers = []
    for d, dirs, files in os.walk(APP):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            if fn.endswith(".py") and os.path.join(d, fn) != os.path.join(APP, "core", "research_training.py"):
                src = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if re.search(r"research_training", src):
                    importers.append(os.path.relpath(os.path.join(d, fn), APP))
    assert importers == []
    p = _py("""
        import json
        before = set(sys.modules)
        import core.research_training
        print(json.dumps(sorted(set(sys.modules) - before)))
    """)
    assert p.returncode == 0, p.stderr
    loaded = set(json.loads(p.stdout))
    bad = [m for m in loaded if m.startswith(("core.paper_trader", "core.trade_execution", "core.safety", "core.coinex",
                                              "core.core_data", "core.history", "core.venues", "core.forward",
                                              "core.live_data", "core.validation", "core.backtester", "requests",
                                              "urllib3", "http.client", "openai", "anthropic")) or
           m in ("main", "run_paper", "streamlit")]
    assert bad == []


def test_default_location_is_the_research_engine_state(monkeypatch, tmp_path):
    monkeypatch.setenv("OF2_STATE_DIR", str(tmp_path / "st"))
    assert O.default_root() == os.path.join(str(tmp_path / "st"), "research_engine")
    assert not (tmp_path / "st").exists()


def test_live_trading_is_still_locked():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
