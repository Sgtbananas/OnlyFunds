"""RL5a independent validation: end-to-end CLI smoke (RL0-RL5, no LLM or network), independence, code and config
provenance, altered artefacts and mismatched metrics, causal-split and cost/baseline checks, incomplete batches,
and that synthetic promotion is impossible. Temporary folders only; subprocesses load the network guard first."""
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from core import research_training as T
from core import research_validation as V
from core.research_engine import candidates as C
from core.research_engine import orchestrator as O

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NOW = datetime(2026, 11, 7, 12, tzinfo=timezone.utc)
BARS = 2000
BATCH = f"rl4a.planted.s7.n{BARS}"

PRELUDE = textwrap.dedent(f"""
    import os, sys
    sys.path.insert(0, {APP!r})
    try:
        import of2_net_guard  # records and blocks external network, as in the parent test run
    except ImportError:
        import socket
        def _blocked(*a, **k):
            raise OSError("network blocked in validation test subprocess")
        socket.socket.connect = _blocked
        socket.getaddrinfo = _blocked
""")


def clock():
    t = [NOW]

    def now():
        t[0] += timedelta(seconds=1)
        return t[0]
    return now


@pytest.fixture(scope="module")
def golden(tmp_path_factory):
    root = tmp_path_factory.mktemp("golden") / "re"
    out = T.run_cycle(str(root), "planted", 7, BARS, now_fn=clock())
    assert out["evaluation_status"] == "EVALUATED"
    return root


@pytest.fixture
def root(golden, tmp_path):
    dst = tmp_path / "re"
    shutil.copytree(golden, dst)
    for d, _, files in os.walk(dst):
        for f in files:
            os.chmod(os.path.join(d, f), 0o666)
    return dst


def _tree(path, skip=()):
    out = {}
    for d, _, files in os.walk(str(path)):
        for fn in files:
            rel = os.path.relpath(os.path.join(d, fn), str(path))
            if fn.endswith(".lock") or rel.split(os.sep)[0] in skip:
                continue
            out[rel] = hashlib.sha256(open(os.path.join(d, fn), "rb").read()).hexdigest()
    return out


def _py(code, timeout=300):
    return subprocess.run([sys.executable, "-c", PRELUDE + textwrap.dedent(code)], cwd=APP, capture_output=True,
                          text=True, timeout=timeout, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def _cli(module, args):
    return _py(f"""
        import runpy
        sys.argv = ["x"] + {list(args)!r}
        runpy.run_module({module!r}, run_name="__main__")
    """)


def _outcome(root, tid="SYN-000001"):
    return root / "training" / BATCH / f"{tid}.outcome.json"


def _reseal(path, mutate):
    rec = json.loads(path.read_bytes())
    body = {k: v for k, v in rec.items() if k != "outcome_sha256"}
    mutate(body)
    if body.get("status") == "ACCEPTED":
        body["returns_sha256"] = V.sha(V.canonical(body["returns"]).encode())
    body["outcome_sha256"] = V.sha(V.canonical({k: v for k, v in body.items() if k != "outcome_sha256"}).encode())
    path.write_bytes((V.canonical(body) + "\n").encode())


def _edit_eval(root, mutate):
    p = root / "training" / BATCH / "evaluation.json"
    ev = json.loads(p.read_text(encoding="utf-8"))
    mutate(ev)
    p.write_text(json.dumps(ev), encoding="utf-8")


def _rejected(root, needle):
    rec = V.validate_batch(str(root), BATCH)
    assert rec["status"] == "REJECTED" and needle in rec["detail"]["reason"], rec["detail"]
    assert rec["promotion"]["allowed"] is False
    return rec


# ============================================================================ end-to-end smoke (CLI only)
def test_end_to_end_train_evaluate_verify_report_from_the_command_line(tmp_path):
    root = tmp_path / "re"
    train = _cli("core.research_training", ["--state-dir", str(root), "run-cycle", "--world", "planted",
                                             "--seed", "7", "--bars", "3000"])
    assert train.returncode == 0 and json.loads(train.stdout)["evaluation_status"] == "EVALUATED", train.stderr
    check = _cli("core.research_validation", ["--state-dir", str(root), "validate", "--batch", "rl4a.planted.s7.n3000"])
    assert check.returncode == 0, check.stderr
    out = json.loads(check.stdout)
    expected = "VERIFIED_COMMITTED" if out["all_code_committed"] else "VERIFIED_WORKING_TREE"
    assert out["status"] == expected and out["written"] is True and out["promotion"]["allowed"] is False
    labels = {t: r["label"] for t, r in out["detail"]["trials"].items()}
    ev = json.load(open(root / "training" / "rl4a.planted.s7.n3000" / "evaluation.json"))
    assert labels == {t: r["label"] for t, r in ev["trials"].items()}
    assert labels["SYN-000001"] == "SYNTHETIC_SIGNAL_DETECTED" and list(labels.values()).count("NO_SYNTHETIC_SIGNAL") == 4
    before = _tree(root)
    again = _cli("core.research_validation", ["--state-dir", str(root), "validate", "--batch", "rl4a.planted.s7.n3000"])
    assert json.loads(again.stdout)["written"] is False and _tree(root) == before
    rec = json.load(open(out["path"]))
    assert rec["research_only"] and rec["synthetic"] and rec["eligible_for_promotion"] is False
    assert rec["eligible_for_profitability_claims"] is False and rec["confirmatory_eligible"] is False
    md = open(out["path"][:-5] + ".md", encoding="utf-8").read().lower()
    assert "promotion: refused" in md and "ineligible" in md


def test_a_noise_batch_validates_with_nothing_detected(tmp_path):
    root = tmp_path / "re"
    T.run_cycle(str(root), "noise", 7, BARS, now_fn=clock())
    rec = V.validate_batch(str(root), f"rl4a.noise.s7.n{BARS}")
    assert rec["status"].startswith("VERIFIED")
    assert {r["label"] for r in rec["detail"]["trials"].values()} == {"NO_SYNTHETIC_SIGNAL"}


def test_the_cumulative_population_is_recomputed_across_batches(tmp_path):
    root = tmp_path / "re"
    T.run_cycle(str(root), "noise", 7, BARS, now_fn=clock())
    T.run_cycle(str(root), "planted", 7, BARS, now_fn=clock())
    rec = V.validate_batch(str(root), BATCH)
    assert rec["status"].startswith("VERIFIED") and rec["detail"]["population_n"] == 10
    assert len(rec["detail"]["datasets_verified"]) == 2


# ============================================================================ independence
def test_the_validator_shares_no_code_with_the_trainer_or_the_stats_library():
    tree = ast.parse(open(os.path.join(APP, "core", "research_validation.py"), encoding="utf-8").read())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
            mods |= {f"{node.module}.{a.name}" for a in node.names}
    assert not [m for m in mods if "research_training" in m or m.startswith("core.stats") or m == "core.stats"]
    assert not [m for m in mods if m.split(".")[0] in ("requests", "urllib", "urllib3", "http", "socket", "ssl",
                                                         "openai", "anthropic")]


def test_the_validator_works_with_the_trainer_and_stats_library_unavailable(golden):
    p = _py(f"""
        import json
        sys.modules["core.research_training"] = None   # importing it would now fail
        sys.modules["core.stats"] = None
        from core import research_validation as V
        rec = V.validate_batch({str(golden)!r}, {BATCH!r})
        print(json.dumps({{"status": rec["status"], "written": rec["written"]}}))
    """)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout)["status"].startswith("VERIFIED")


def test_importing_the_validator_loads_no_live_trading_or_network_code():
    p = _py("""
        import json
        before = set(sys.modules)
        import core.research_validation
        print(json.dumps(sorted(set(sys.modules) - before)))
    """)
    assert p.returncode == 0, p.stderr
    loaded = set(json.loads(p.stdout))
    bad = [m for m in loaded if m.startswith(("core.paper_trader", "core.trade_execution", "core.safety", "core.coinex",
                                              "core.core_data", "core.history", "core.venues", "core.forward",
                                              "core.live_data", "core.stats", "core.research_training", "requests",
                                              "urllib3", "http.client", "openai", "anthropic")) or
           m in ("main", "run_paper", "streamlit")]
    assert bad == []


# ============================================================================ provenance
def test_code_provenance_records_every_implementation_file_and_uncommitted_work():
    p = V.code_provenance()
    for f in ("core/research_validation.py", "core/research_engine/jobs.py", "core/stats/dsr.py",
              "core/research_engine/candidates.py"):
        assert f in p["files"]
        want = hashlib.sha256(open(os.path.join(APP, f), "rb").read().replace(b"\r\n", b"\n")).hexdigest()
        assert p["files"][f] == want
    assert len([f for f in p["files"] if f.startswith("core/research_") and f.count("/") == 1]) == 2
    assert p["validator_sha256"] == p["files"]["core/research_validation.py"]
    assert set(p["file_status"].values()) <= {"committed", "uncommitted"}
    if not p["all_committed"]:
        assert "uncommitted" in p["file_status"].values()


def test_committed_code_gives_a_committed_status_and_git_failure_does_not(root, monkeypatch):
    monkeypatch.setattr(V.PV, "git_state", lambda: {"commit": "a" * 40, "branch": "b", "dirty": False,
                                                    "dirty_files": []})
    assert V.validate_batch(str(root), BATCH)["status"] == "VERIFIED_COMMITTED"
    monkeypatch.setattr(V.PV, "git_state", lambda: (_ for _ in ()).throw(RuntimeError("no git")))
    rec = V.validate_batch(str(root), BATCH)
    assert rec["status"] == "VERIFIED_WORKING_TREE" and rec["code_provenance"]["all_committed"] is False
    monkeypatch.setattr(V.PV, "git_state", lambda: {"commit": "a" * 40, "branch": "b", "dirty": True,
                                                    "dirty_files": ['"OnlyFunds_x/other.py"',
                                                                    f'"{os.path.basename(APP)}/core/stats/"']})
    rec = V.validate_batch(str(root), BATCH)
    assert rec["status"] == "VERIFIED_WORKING_TREE" and rec["code_provenance"]["file_status"]["core/stats/dsr.py"] == \
        "uncommitted"


def test_a_code_change_writes_a_new_record_and_keeps_the_old_one(root, monkeypatch):
    first = V.validate_batch(str(root), BATCH)
    real = V.code_provenance

    def changed():
        p = real()
        p["files"] = dict(p["files"], **{"core/research_engine/jobs.py": "0" * 64})
        return p
    monkeypatch.setattr(V, "code_provenance", changed)
    second = V.validate_batch(str(root), BATCH)
    assert first["path"] != second["path"] and os.path.exists(first["path"]) and second["written"]


def test_a_different_protocol_is_a_provenance_failure(tmp_path):
    root = tmp_path / "re"
    T.run_cycle(str(root), "planted", 7, BARS, now_fn=clock(), config=dict(T.CONFIG, cost_per_side=0.001))
    _rejected(root, "config")


# ============================================================================ altered artefacts and mismatched metrics
def test_an_edited_outcome_byte_is_rejected(root):
    p = _outcome(root)
    p.write_bytes(p.read_bytes().replace(b'"direction":1', b'"direction":-1'))
    _rejected(root, "seal")


@pytest.mark.parametrize("what,mutate,needle", [
    ("returns", lambda b: b["returns"]["strategy"].__setitem__(5, b["returns"]["strategy"][5] + 1e-4), "returns"),
    ("fitted", lambda b: b["fitted"].update(direction=-1), "fitted"),
    ("test", lambda b: b["test"].update(sharpe_per_bar=b["test"]["sharpe_per_bar"] * 1.01), "test"),
    ("split", lambda b: b["split"].update(embargo=10), "split"),
    ("preprocessing", lambda b: b["preprocessing"].update(mean=b["preprocessing"]["mean"] + 1e-3), "preprocessing"),
    ("config", lambda b: (b["config"].update(cost_per_side=0.0), b.update(config_hash="x")), "config"),
    ("spec", lambda b: b.update(spec_hash="0" * 64), "spec_hash"),
    ("dataset", lambda b: b.update(dataset_fingerprint="0" * 64), "dataset_fingerprint"),
])
def test_a_consistently_resealed_but_wrong_outcome_is_rejected(root, what, mutate, needle):
    _reseal(_outcome(root), mutate)
    _rejected(root, needle)


@pytest.mark.parametrize("mutate,needle", [
    (lambda ev: ev["trials"]["SYN-000001"].update(label="NO_SYNTHETIC_SIGNAL"), "label"),
    (lambda ev: ev["trials"]["SYN-000002"].update(label="SYNTHETIC_SIGNAL_DETECTED"), "label"),
    (lambda ev: ev["trials"]["SYN-000001"]["dsr"].update(dsr=0.5), "dsr"),
    (lambda ev: ev["trials"]["SYN-000003"].update(holm_adjusted_p=0.01), "holm"),
    (lambda ev: ev["trials"]["SYN-000004"]["bootstrap_diff"].update(ci_low=0.1), "bootstrap"),
    (lambda ev: ev["population"].update(n_trials=4), "population"),
    (lambda ev: ev.update(eligible_for_promotion=True), "eligible_for_promotion"),
    (lambda ev: ev.update(eligible_for_profitability_claims=True), "eligible_for_profitability_claims"),
    (lambda ev: ev.update(config=dict(ev["config"], dsr_bar=0.5)), "config"),
    (lambda ev: ev["trials"].pop("SYN-000005"), "missing"),
])
def test_an_altered_evaluation_is_rejected(root, mutate, needle):
    _edit_eval(root, mutate)
    _rejected(root, needle)


def test_altered_dataset_files_are_rejected(root):
    seg = root / "datasets" / f"synthetic.rl4a.planted.s7.n{BARS}" / "seg-000001.csv"
    data = bytearray(seg.read_bytes())
    i = data.index(b"\n", 200) + 20
    data[i] = ord("7") if data[i] != ord("7") else ord("8")
    seg.write_bytes(bytes(data))
    _rejected(root, "dataset")


def test_a_tampered_register_is_rejected(root):
    p = root / "candidates" / "register.jsonl"
    lines = p.read_bytes().splitlines(keepends=True)
    lines[1] = lines[1].replace(b'"lookback":1}', b'"lookback":2}')
    p.write_bytes(b"".join(lines))
    _rejected(root, "register")


def test_a_rechained_register_with_a_wrong_result_is_rejected(root):
    p = root / "candidates" / "register.jsonl"
    events = [json.loads(l) for l in p.read_bytes().splitlines()]
    for e in events:
        if e["type"] == "TRIAL_RESULT" and e["trial_id"] == "SYN-000002":
            e["result"]["sharpe_per_bar"] += 0.01
    prev, out = C.GENESIS, []
    for e in events:
        e["prev_sha256"] = prev
        line = C.canonical(e)
        prev = C.digest_line(line)
        out.append((line + "\n").encode())
    p.write_bytes(b"".join(out))
    assert C.CandidateRegister(str(root)).verify()["ok"]  # the chain itself is consistent ...
    _rejected(root, "registered result")  # ... but the recomputation disagrees


def test_a_missing_outcome_is_rejected(root):
    os.remove(_outcome(root, "SYN-000003"))
    _rejected(root, "SYN-000003")


def test_an_engine_under_integrity_halt_is_not_validated(root):
    O.write_halt(str(root), ["test"], NOW)
    _rejected(root, "integrity halt")


def test_a_buggy_but_self_consistent_trainer_is_caught(tmp_path, monkeypatch):
    """A trainer that forgot the final exit cost produces internally consistent files; recomputation catches it."""
    real = T._net
    monkeypatch.setattr(T, "_net", lambda pos, rets, cost, close_out=True: real(pos, rets, cost, close_out=False))
    root = tmp_path / "re"
    T.run_cycle(str(root), "planted", 7, BARS, now_fn=clock())
    monkeypatch.setattr(T, "_net", real)
    _rejected(root, "differs from the independent recomputation")


# ============================================================================ causal split, costs, baseline
def _data():
    from core.research_engine import datasource as DS
    rows = DS.SyntheticSource("SYNRLA", "1h", seed=7, world="planted", beta=0.004).bars(0, BARS)
    return np.array([r["close"] for r in rows]), np.array([r["created_at"] for r in rows], dtype=np.int64)


SPEC = {"family": "momentum_sign", "params": {"lookback": 1}}


@pytest.mark.parametrize("change,needle", [(dict(embargo_bars=0), "causal"), (dict(train_fraction=1.0), "causal"),
                                           (dict(cost_per_side=0.0), "positive cost")])
def test_the_protocol_must_have_a_causal_split_and_costs(change, needle):
    close, times = _data()
    with pytest.raises(V.ValidationFailure) as e:
        V.recompute_trial(SPEC, close, times, dict(V.PROTOCOL, **change))
    assert needle in str(e.value)


def test_unordered_timestamps_break_the_causal_split():
    close, times = _data()
    bad = times.copy()
    bad[int(BARS * 0.6) - 1] = bad[-1] + 1
    with pytest.raises(V.ValidationFailure):
        V.recompute_trial(SPEC, close, bad)


def test_a_look_ahead_feature_is_caught_by_the_validator(monkeypatch):
    close, times = _data()
    real = V._feature

    def peek(family, c, p):
        f = real(family, c, p)
        f[:-1] = c[1:] / c[:-1] - 1
        return f
    monkeypatch.setattr(V, "_feature", peek)
    with pytest.raises(V.ValidationFailure) as e:
        V.recompute_trial(SPEC, close, times)
    assert "not causal" in str(e.value)


def test_the_independent_recomputation_matches_the_trainer_for_every_family():
    close, times = _data()
    for s in T.fixed_specs("synthetic.x"):
        mine, _ = V.recompute_trial(s, close, times)
        theirs = T.train_and_evaluate(s, close, times)
        for key in ("split", "preprocessing", "fitted", "test", "moments", "returns"):
            assert V.close_enough(theirs[key], mine[key]), (s["family"], key)


def test_baseline_and_costs_are_checked():
    close, times = _data()
    rec, _ = V.recompute_trial(SPEC, close, times)
    base = np.array(rec["returns"]["baseline"])
    rets = close[1:] / close[:-1] - 1
    held = rets[rec["split"]["test_start"]:]
    assert np.isclose(base.sum(), held.sum() - 2 * V.PROTOCOL["cost_per_side"])
    assert rec["test"]["position_changes"] > 100


# ============================================================================ incomplete batches and promotion
def test_an_incomplete_batch_is_not_validated(tmp_path):
    root = tmp_path / "re"
    T.run_cycle(str(root), "planted", 7, 600, now_fn=clock())
    rec = V.validate_batch(str(root), "rl4a.planted.s7.n600")
    assert rec["status"] == "NOT_VALIDATED_INCOMPLETE_BATCH" and rec["promotion"]["allowed"] is False
    p = _cli("core.research_validation", ["--state-dir", str(root), "validate", "--batch", "rl4a.planted.s7.n600"])
    assert p.returncode == 2


def test_unknown_batches_are_rejected(root):
    rec = V.validate_batch(str(root), "rl4a.unknown.s1.n2000")
    assert rec["status"] == "REJECTED" and "no registered trials" in rec["detail"]["reason"]


def test_promotion_is_impossible_whatever_the_result(root, monkeypatch):
    monkeypatch.setattr(V.PV, "git_state", lambda: {"commit": "a" * 40, "branch": "b", "dirty": False,
                                                    "dirty_files": []})
    rec = V.validate_batch(str(root), BATCH)
    assert rec["status"] == "VERIFIED_COMMITTED"
    assert V.promotion_decision(rec) == {"allowed": False, "reason": V.PROMOTION_REFUSAL}
    assert rec["eligible_for_promotion"] is False and rec["promotion"]["allowed"] is False
    callables = [n for n in dir(V) if callable(getattr(V, n)) and "promot" in n.lower()]
    assert callables == ["promotion_decision"]


# ============================================================================ write boundaries
def test_validation_writes_only_its_own_write_once_record(root):
    before = _tree(root, skip=("validation",))
    rec = V.validate_batch(str(root), BATCH)
    assert _tree(root, skip=("validation",)) == before
    written = _tree(root / "validation")
    assert sorted(written) == sorted([os.path.join(BATCH, os.path.basename(rec["path"])),
                                      os.path.join(BATCH, os.path.basename(rec["path"])[:-5] + ".md")])
    from core.research_engine.jobs import OutputExists, write_once_bytes
    with pytest.raises(OutputExists):
        write_once_bytes(rec["path"], b"replacement")


def test_default_location_and_live_lock(monkeypatch, tmp_path):
    monkeypatch.setenv("OF2_STATE_DIR", str(tmp_path / "st"))
    assert O.default_root() == os.path.join(str(tmp_path / "st"), "research_engine")
    assert not (tmp_path / "st").exists()
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
