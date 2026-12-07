"""Independent verifier for the synthetic 5-10 versus up-to-50-pair comparison.

Recomputation from pinned inputs, the point-in-time universe, common windows and rules, costs, net P&L, the paired
results, fail-closed rejection of tampering and inadequate holdouts, independence from the harness and the RL2
library, and isolation. Temporary folders only; every child process loads the network guard through a
``sitecustomize`` on PYTHONPATH.

**Effective-position mapping:** the verifier implements the declared rule (correlations among the pairs actually
held). The harness's old mapping read arm positions as panel columns; CMP-FIX corrected it. ``corrected`` runs the
fixed harness as it is. ``raw`` re-injects the old arm-local mapping for one run, and the verifier must then reject
exactly that metric and nothing else, so a misalignment stays detectable."""
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from datetime import datetime, timezone

import numpy as np
import pytest

from core import comparison_verifier as V
from core import universe_comparison as U
from core.research_engine import jobs as J
from core.research_engine import orchestrator as O
from core.stats import bootstrap as SB
from core.stats import dsr as SD
from core.stats import multiple as SM
from core.stats import power as SP

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HOLDOUT = 300  # the synthetic power plan needs at least 265
SITE = textwrap.dedent("""
    try:
        import of2_net_guard  # records and blocks external network, as in the parent test run
    except ImportError:
        import socket
        def _blocked(*a, **k):
            raise OSError("network blocked in verifier test process")
        socket.socket.connect = _blocked
        socket.getaddrinfo = _blocked
""")
ALL_CHECKS = {"labels_ineligible", "common_rules", "holdout_adequate", "window", "point_in_time_screen",
              "arms_from_one_ranking", "outcomes_match_plan", "common_window", "registered_before_execution",
              "net_pnl", "transaction_costs", "baseline", "risk_caps", "effective_positions", "arm_metrics",
              "population", "paired_results", "holm", "labels_and_dsr", "evaluation_matches_plan"}


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(SITE)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(site)] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    return tmp_path


def cli(*args, timeout=600):
    p = subprocess.run([sys.executable, "-m", "core.comparison_verifier", *args], cwd=APP, capture_output=True,
                       text=True, timeout=timeout, env=dict(os.environ))
    try:
        out = json.loads(p.stdout)
    except ValueError:
        out = None
    return p.returncode, out, p


def _tree(path):
    out = {}
    for d, _, files in os.walk(str(path)):
        for fn in files:
            if not fn.endswith(".lock"):
                rel = os.path.relpath(os.path.join(d, fn), str(path))
                out[rel] = hashlib.sha256(open(os.path.join(d, fn), "rb").read()).hexdigest()
    return out


def _old_arm_local_eff(cols, eff):
    """The pre-CMP-FIX mapping: the arm's holdings positions read as panel column numbers."""
    def misaligned(view, held, config):
        old = np.zeros(held.size, dtype=bool)
        old[[i for i, c in enumerate(cols["now"]) if held[c]]] = True
        return eff(view, old, config)
    return misaligned


@pytest.fixture(scope="module")
def corrected(tmp_path_factory):
    """Two plans in one state (planted, then noise), run by the fixed harness as it is."""
    root = str(tmp_path_factory.mktemp("cmpv") / "re")
    a = U.run(root, "planted", 7, 8, 50, HOLDOUT)
    b = U.run(root, "noise", 7, 8, 50, HOLDOUT)
    assert a["exit_code"] == 0 and b["exit_code"] == 0, (a, b)
    return {"root": root, "planted": a["plan_id"], "noise": b["plan_id"], "out": a}


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    """One plan run with the old arm-local effective-position mapping re-injected (test only)."""
    root = str(tmp_path_factory.mktemp("cmpv_raw") / "re")
    cols, sim = {}, U.simulate_arm

    def tracked(panel, symbols, *a, **k):
        cols["now"] = np.array([panel.symbols.index(s) for s in symbols])
        return sim(panel, symbols, *a, **k)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(U, "simulate_arm", tracked)
        mp.setattr(U, "_effective_positions", _old_arm_local_eff(cols, U._effective_positions))
        out = U.run(root, "planted", 7, 8, 50, HOLDOUT)
    assert out["exit_code"] == 0, out
    return {"root": root, "planted": out["plan_id"]}


def copy_state(f, tmp_path):
    dst = str(tmp_path / "copy")
    shutil.copytree(f["root"], dst)
    return dst


def failed(rec):
    return rec["detail"].get("failed_checks")


def forge_plan(root, plan_id, mutate):
    """Rewrite the register consistently: mutated plan, recomputed content hash and a rebuilt chain."""
    path = os.path.join(root, "comparison", "register.jsonl")
    events = [json.loads(x) for x in open(path, "rb").read().decode("utf-8").split("\n")[:-1]]
    for e in events:
        if e.get("type") == "PLAN_REGISTERED" and e["plan_id"] == plan_id:
            mutate(e["plan"])
            e["content_hash"] = J.sha256_bytes(J.canonical(e["plan"]).encode())
    prev, lines = J.GENESIS, []
    for i, e in enumerate(events):
        e.update(seq=i, prev_sha256=prev)
        lines.append(J.canonical(e))
        prev = J.digest_line(lines[-1])
    open(path, "wb").write(("\n".join(lines) + "\n").encode())


def outcome_path(root, plan_id, arm):
    plan = V.replay(V.read_register(root)[0])[0][plan_id]
    return os.path.join(root, "comparison", plan_id, f"{plan['trial_ids'][arm]}.outcome.json")


def reseal(path, mutate):
    rec = json.loads(open(path, "rb").read().decode("utf-8"))
    body = {k: v for k, v in rec.items() if k != "outcome_sha256"}
    mutate(body)
    body["series_sha256"] = J.sha256_bytes(J.canonical(body["series"]).encode())
    data = J.canonical(dict(body, outcome_sha256=J.sha256_bytes(J.canonical(body).encode()))) + "\n"
    open(path, "wb").write(data.encode())


def edit_evaluation(root, plan_id, mutate):
    path = os.path.join(root, "comparison", plan_id, "evaluation.json")
    ev = json.load(open(path, encoding="utf-8"))
    mutate(ev)
    open(path, "w", encoding="utf-8").write(json.dumps(ev, indent=1, sort_keys=True) + "\n")


def plan_of(root, plan_id):
    return V.replay(V.read_register(root)[0])[0][plan_id]["plan"]


# ============================================================================ verified path
def test_a_fresh_comparison_is_recomputed_from_pinned_inputs_and_verified(corrected, tmp_path):
    root = copy_state(corrected, tmp_path)
    before = {k: v for k, v in _tree(root).items() if not k.startswith(V.VERIFY_DIR)}
    rec = V.verify_plan(root, corrected["planted"])
    assert rec["status"] == ("VERIFIED_WORKING_TREE" if rec["code_provenance"]["uncommitted_core_paths"]
                             else "VERIFIED_COMMITTED"), rec["detail"]
    d = rec["detail"]
    assert set(d["checks"]) == ALL_CHECKS and not any(d["checks"].values()) and d["failed_checks"] == []
    ev = json.load(open(os.path.join(root, "comparison", corrected["planted"], "evaluation.json"), encoding="utf-8"))
    assert d["recomputed"]["label"] == ev["label"]
    assert d["recomputed"]["paired"]["mean"] == pytest.approx(ev["paired"]["mean"], rel=1e-9, abs=1e-12)
    assert d["recomputed"]["min_holdout_bars"] == 265 and d["recomputed"]["holdout_bars"] == HOLDOUT
    assert d["population_at_evaluation"] == 2 and d["population_now"] == 4 and "population_note" in d
    assert rec["written"] is True and os.path.exists(rec["path"])
    again = V.verify_plan(root, corrected["planted"])
    assert again["written"] is False and again["path"] == rec["path"]  # an identical record is never rewritten
    after = _tree(root)
    assert {k: v for k, v in after.items() if not k.startswith(V.VERIFY_DIR)} == before  # read-only on inputs
    assert {k.split(os.sep)[0] for k in after} - {k.split(os.sep)[0] for k in before} == {V.VERIFY_DIR}


def test_the_later_plan_verifies_over_the_whole_cumulative_population(corrected, tmp_path):
    rec = V.verify_plan(copy_state(corrected, tmp_path), corrected["noise"])
    assert rec["status"].startswith("VERIFIED"), rec["detail"]
    assert rec["detail"]["population_at_evaluation"] == 4 == rec["detail"]["population_now"]


def test_the_old_misaligned_mapping_is_rejected_only_on_effective_positions(raw, tmp_path):
    rec = V.verify_plan(copy_state(raw, tmp_path), raw["planted"])
    assert rec["status"] == "REJECTED_MISMATCH" and failed(rec) == ["effective_positions"], rec["detail"]
    assert all(x.split(":")[0] in ("narrow", "broad") for x in rec["detail"]["checks"]["effective_positions"])


def test_every_record_is_synthetic_ineligible_and_unpromotable(corrected, tmp_path):
    rec = V.verify_plan(copy_state(corrected, tmp_path), corrected["planted"])
    saved = json.load(open(rec["path"], encoding="utf-8"))
    for r in (rec, saved):
        assert r["research_only"] is True and r["synthetic"] is True and "SYNTHETIC" in r["evidence"]
        assert all(r[k] is False for k in V.FLAGS_FALSE)
        assert r["promotion"]["allowed"] is False and set(r["real_data_gates_pending"]) == set(V.REAL_DATA_GATES)
    assert V.promotion_decision(saved)["allowed"] is False
    assert not [n for n in dir(V) if "promot" in n.lower() and callable(getattr(V, n)) and n != "promotion_decision"]


# ============================================================================ tampering and inadequate holdouts
def test_an_edited_register_line_breaks_the_chain(corrected, tmp_path):
    root = copy_state(corrected, tmp_path)
    path = os.path.join(root, "comparison", "register.jsonl")
    raw_ = open(path, "rb").read()
    open(path, "wb").write(raw_.replace(b'"world":"planted"', b'"world":"plantex"', 1))
    rec = V.verify_plan(root, corrected["planted"])
    assert rec["status"] == "REJECTED" and "chain broken" in rec["detail"]["reason"]


def test_a_resealed_outcome_with_altered_net_returns_is_rejected(corrected, tmp_path):
    root = copy_state(corrected, tmp_path)

    def bump(body):
        body["series"]["net"][10] += 0.001
    reseal(outcome_path(root, corrected["planted"], "broad"), bump)
    rec = V.verify_plan(root, corrected["planted"])
    assert rec["status"] == "REJECTED_MISMATCH" and {"net_pnl", "transaction_costs"} <= set(failed(rec))


def test_consistently_understated_costs_are_rejected(corrected, tmp_path):
    root = copy_state(corrected, tmp_path)

    def halve(body):
        s = body["series"]
        s["cost"] = [c / 2 for c in s["cost"]]
        s["net"] = [g - c for g, c in zip(s["gross"], s["cost"])]  # internally consistent: net = gross - cost
    reseal(outcome_path(root, corrected["planted"], "narrow"), halve)
    rec = V.verify_plan(root, corrected["planted"])
    assert {"transaction_costs", "net_pnl"} <= set(failed(rec)), rec["detail"]
    assert not any("gross minus cost" in x for x in rec["detail"]["checks"]["transaction_costs"])


@pytest.mark.parametrize("mutate,check", [
    (lambda ev: ev.update(label="SYNTHETIC_DIFFERENCE_BROAD_AHEAD"), "labels_and_dsr"),
    (lambda ev: ev["paired"].update(ci_low=ev["paired"]["ci_low"] + 1e-4), "paired_results"),
    (lambda ev: ev["holm"]["adjusted"].update(broad_vs_narrow=0.001), "holm"),
    (lambda ev: ev.update(eligible_for_promotion=True), "labels_ineligible"),
    (lambda ev: ev["arms_detail"]["narrow"]["dsr"].update(dsr=0.99), "labels_and_dsr"),
])
def test_an_altered_evaluation_is_rejected(corrected, tmp_path, mutate, check):
    root = copy_state(corrected, tmp_path)
    edit_evaluation(root, corrected["planted"], mutate)
    rec = V.verify_plan(root, corrected["planted"])
    assert rec["status"] == "REJECTED_MISMATCH" and check in failed(rec), rec["detail"]


def test_altered_pinned_data_is_rejected(corrected, tmp_path):
    root = copy_state(corrected, tmp_path)
    did = plan_of(root, corrected["planted"])["datasets"]["SYNP001"]["dataset_id"]
    d = os.path.join(root, "datasets", did)
    csv = open(os.path.join(d, "seg-000001.csv"), "rb").read()
    lines = csv.split(b"\n")
    lines[5] = lines[5][:-1] + (b"1" if lines[5][-1:] != b"1" else b"2")
    open(os.path.join(d, "seg-000001.csv"), "wb").write(b"\n".join(lines))
    rec = V.verify_plan(root, corrected["planted"])
    assert rec["status"] == "REJECTED" and "does not match its hash" in rec["detail"]["reason"]
    man_path = os.path.join(d, "seg-000001.manifest.json")  # now also re-hash the manifest consistently
    man = json.load(open(man_path, encoding="utf-8"))
    man["csv_sha256"] = J.sha256_bytes(open(os.path.join(d, "seg-000001.csv"), "rb").read())
    open(man_path, "w", encoding="utf-8").write(json.dumps(man, indent=1, sort_keys=True) + "\n")
    rec = V.verify_plan(root, corrected["planted"])
    assert rec["status"] == "REJECTED" and "pinned fingerprint" in rec["detail"]["reason"]


def test_a_forged_screen_that_ranks_a_pair_listed_after_the_window_is_rejected(corrected, tmp_path):
    root = copy_state(corrected, tmp_path)

    def promote_unlisted(plan):
        late = next(s for s, why in plan["screen"]["excluded"].items() if why.startswith("not listed"))
        del plan["screen"]["excluded"][late]
        plan["screen"]["ranking"].insert(0, {"symbol": late, "median_quote_volume": 9e9, "cluster": 0})
        ranked = [r["symbol"] for r in plan["screen"]["ranking"]]
        plan["arms"]["narrow"]["symbols"] = ranked[:plan["arms"]["narrow"]["size"]]
        plan["arms"]["broad"]["symbols"] = ranked[:plan["arms"]["broad"]["size_requested"]]
    forge_plan(root, corrected["planted"], promote_unlisted)
    rec = V.verify_plan(root, corrected["planted"])
    assert {"point_in_time_screen", "arms_from_one_ranking"} <= set(failed(rec)), rec["detail"]
    assert "population" in failed(rec)  # the rebuilt chain no longer contains the head the evaluation recorded


@pytest.mark.parametrize("change,needle", [
    ({"effect_per_bar": 0.0005}, "below the recomputed minimum"),
    ({"family_size": 1}, "the declared family has 3"),
    ({"two_sided": False}, "planned one-sided"),
])
def test_an_inadequate_holdout_plan_is_rejected_even_when_consistently_registered(corrected, tmp_path, change,
                                                                                  needle):
    root = copy_state(corrected, tmp_path)

    def weaken(plan):
        plan["power"] = U.planned_min_holdout(dict(plan["power"]["params"], **change))  # a self-consistent record
    forge_plan(root, corrected["planted"], weaken)
    rec = V.verify_plan(root, corrected["planted"])
    assert rec["status"] == "REJECTED" and needle in rec["detail"]["reason"], rec["detail"]


def test_an_understated_recorded_minimum_holdout_is_rejected(corrected, tmp_path):
    root = copy_state(corrected, tmp_path)
    forge_plan(root, corrected["planted"], lambda plan: plan["power"].update(min_holdout_bars=100))
    rec = V.verify_plan(root, corrected["planted"])
    assert rec["status"] == "REJECTED" and "differs from the recomputation" in rec["detail"]["reason"]


def test_a_cost_free_or_unimplemented_configuration_is_rejected(corrected, tmp_path):
    root = copy_state(corrected, tmp_path)
    forge_plan(root, corrected["planted"], lambda plan: plan["config"]["costs"].update(fee_per_side=0.0))
    rec = V.verify_plan(root, corrected["planted"])
    assert rec["status"] == "REJECTED" and "fee_per_side must be explicit and positive" in rec["detail"]["reason"]
    root2 = copy_state(corrected, tmp_path / "b")
    forge_plan(root2, corrected["planted"], lambda plan: plan["config"]["signal"].update(family="breakout"))
    assert "does not implement" in V.verify_plan(root2, corrected["planted"])["detail"]["reason"]


def test_arms_on_different_bars_are_rejected(corrected, tmp_path):
    root = copy_state(corrected, tmp_path)

    def shift(body):
        body["series"]["open_ms"] = [t + 86_400_000 for t in body["series"]["open_ms"]]
    reseal(outcome_path(root, corrected["planted"], "broad"), shift)
    assert "common_window" in failed(V.verify_plan(root, corrected["planted"]))


def test_the_external_anchor_detects_a_consistent_forgery(corrected, tmp_path):
    root = copy_state(corrected, tmp_path)
    reg = V.replay(V.read_register(root)[0])[0][corrected["planted"]]
    good = V.verify_plan(root, corrected["planted"], expect_plan_sha256=reg["content_hash"])
    assert good["status"].startswith("VERIFIED") and good["detail"]["external_anchor_checked"] is True
    bad = V.verify_plan(root, corrected["planted"], expect_plan_sha256="0" * 64)
    assert bad["status"] == "REJECTED" and "external anchor" in bad["detail"]["reason"]


def test_a_halted_engine_and_incomplete_evaluations_are_not_verified(corrected, tmp_path):
    root = copy_state(corrected, tmp_path)
    edit_evaluation(root, corrected["planted"], lambda ev: ev.update(status="INCOMPLETE_REJECTED_ARMS"))
    assert V.verify_plan(root, corrected["planted"])["status"] == "NOT_VERIFIED_INCOMPLETE"
    os.remove(os.path.join(root, "comparison", corrected["planted"], "evaluation.json"))
    assert V.verify_plan(root, corrected["planted"])["status"] == "NOT_VERIFIED_NO_EVALUATION"
    O.write_halt(root, ["test halt"], datetime(2026, 11, 8, tzinfo=timezone.utc))
    rec = V.verify_plan(root, corrected["planted"])
    assert rec["status"] == "REJECTED" and "integrity halt" in rec["detail"]["reason"]


def test_non_synthetic_datasets_are_refused_until_the_real_data_gates_are_decided(corrected, tmp_path):
    root = copy_state(corrected, tmp_path)
    did = plan_of(root, corrected["planted"])["datasets"]["SYNP001"]["dataset_id"]
    with pytest.raises(V.ValidationFailure, match="not a synthetic id"):
        V.read_pinned_dataset(root, "exploration.venue.btcusdt.1d")
    path = os.path.join(root, "datasets", did, "dataset.json")
    decl = json.load(open(path, encoding="utf-8"))
    decl.update(role="EXPLORATION", synthetic=False)
    open(path, "w", encoding="utf-8").write(json.dumps(decl))
    with pytest.raises(V.ValidationFailure, match="real-data verification is not enabled"):
        V.read_pinned_dataset(root, did)


# ============================================================================ independent rules and statistics
def test_the_screen_and_decisions_use_only_earlier_bars(corrected):
    plan = plan_of(corrected["root"], corrected["planted"])
    p = V.build_panel(corrected["root"], plan)
    start = plan["window"]["start_index"]
    cfg = plan["config"]
    cols = np.array([p["symbols"].index(s) for s in plan["arms"]["broad"]["symbols"]])
    base = V.targets(p, cols, start, start + 60, cfg)
    t0 = start + 30
    close, qvol = p["close"].copy(), p["qvol"].copy()
    close[t0:] *= np.exp(np.random.default_rng(3).normal(0, 0.2, close[t0:].shape))
    qvol[t0:] *= 50.0
    later = V.targets(dict(p, **V.derive(close, qvol)), cols, start, start + 60, cfg)
    for i in range(30):
        assert all(np.array_equal(base[i][k], later[i][k]) for k in ("w", "beta", "adv", "gone"))
    assert any(not np.array_equal(base[i]["w"], later[i]["w"]) for i in range(31, 60))  # the probe can fail
    close, qvol = p["close"].copy(), p["qvol"].copy()  # now change every bar from the window start onwards
    close[start:] *= 3.0
    qvol[start:] *= 1e-3
    ref = V.screen(p["close"][:start], p["qvol"][:start], p["symbols"], p["clusters"], cfg["screen"])
    assert V.screen(close[:start], qvol[:start], p["symbols"], p["clusters"], cfg["screen"]) == ref
    assert [r["symbol"] for r in ref["ranking"]] == [r["symbol"] for r in plan["screen"]["ranking"]]
    qvol[start - 1] *= 1e-6  # a change before the window does move the screen, so the check can fail
    assert V.screen(close[:start], qvol[:start], p["symbols"], p["clusters"], cfg["screen"]) != ref


def test_the_bootstrap_matches_the_declared_procedure():
    rng = np.random.default_rng(11)
    for n, block in ((300, 20), (731, 20), (97, 7)):
        v = rng.normal(0.0002, 0.01, n)
        mine = V.circular_bootstrap(v, block, 500, 5)
        ref = SB.circular_block_bootstrap_mean(v, block, 500, 5)
        assert mine["p_one_sided_le_0"] == ref.p_one_sided_le_0
        for k, r in (("mean", ref.estimate), ("ci_low", ref.ci_low), ("ci_high", ref.ci_high)):
            assert mine[k] == pytest.approx(r, rel=1e-10, abs=1e-14)


def test_holm_dsr_moments_and_power_match_their_declarations():
    p = {"a": 0.01, "b": 0.04, "c": 0.04, "d": 0.3}
    assert V.holm(p) == pytest.approx(SM.holm_adjust(p))
    r = np.random.default_rng(2).normal(0.001, 0.02, 400)
    m, ref = V.moments(r), SD.sharpe_moments(r)
    assert [m[k] for k in ("sharpe", "skew", "kurtosis")] == pytest.approx([ref.sharpe, ref.skew, ref.kurtosis])
    assert V.sr0(4, 0.002) == pytest.approx(SD.expected_max_sharpe(4, 0.002))
    z, d = V.dsr(m, 0.03)
    assert z == pytest.approx(SD.psr_z(ref, 0.03)) and d == pytest.approx(SD.probabilistic_sharpe(ref, 0.03))
    for eff in (0.0005, 0.001, 0.002):
        for fam in (1, 3):
            for two in (True, False):
                params = {"effect_per_bar": eff, "sd_per_bar": 0.01, "alpha": 0.05, "family_size": fam, "power": 0.8,
                          "two_sided": two, "variance_inflation": 1.5}
                mine = V.min_holdout(params)["min_holdout_bars"]
                assert mine == U.planned_min_holdout(params)["min_holdout_bars"] == SP.min_sample_size(
                    eff, 0.01 * 1.5 ** 0.5, 0.05 / fam, 0.8, two)
    with pytest.raises(V.ValidationFailure):
        V.min_holdout(dict(params, variance_inflation=0.5))


# ============================================================================ command line, independence, isolation
def test_the_command_line_verifies_rejects_and_refuses(corrected, guarded):
    root = copy_state(corrected, guarded)
    rc, out, p = cli("--state-dir", root, "verify", "--plan", corrected["planted"])
    assert rc == 0 and out["status"].startswith("VERIFIED"), p.stderr
    edit_evaluation(root, corrected["planted"], lambda ev: ev.update(label="SYNTHETIC_DIFFERENCE_BROAD_AHEAD"))
    rc, out, _ = cli("--state-dir", root, "verify", "--plan", corrected["planted"])
    assert rc == 2 and out["status"] == "REJECTED_MISMATCH"
    assert cli("verify", "--plan", corrected["planted"])[0] == O.EXIT_REFUSED
    assert cli("--state-dir", root, "verify", "--plan", "../escape")[0] == O.EXIT_REFUSED
    inside = os.path.join(APP, "state", "cmpv-test-never-created")
    assert cli("--state-dir", inside, "verify", "--plan", corrected["planted"])[0] == O.EXIT_REFUSED
    assert not os.path.exists(inside)


def test_the_verifier_imports_neither_the_harness_nor_the_rl2_library(guarded):
    src = open(os.path.join(APP, "core", "comparison_verifier.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names] + \
        [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert {n for n in names if n.startswith("core")} <= {
        "core", "core.research_engine", "core.research_engine.jobs"}
    assert not [n for n in names if n.split(".")[0] in ("socket", "requests", "urllib", "urllib3", "http", "ssl",
                                                       "ccxt", "websocket", "websockets", "subprocess", "asyncio")]
    assert "universe_comparison" not in src and not re.search(r"core\.stats|core import stats", src)
    p = subprocess.run([sys.executable, "-c", "import sys, json; import core.comparison_verifier; "
                        "print(json.dumps(sorted(sys.modules)))"], cwd=APP, capture_output=True, text=True,
                       timeout=120, env=dict(os.environ))
    loaded = json.loads(p.stdout)
    assert not [m for m in loaded if m.startswith(("core.stats", "core.universe_comparison", "core.trade_execution",
                                                   "core.paper_trader", "core.coinex_client"))
                or m.split(".")[0] in ("pandas", "scipy", "requests", "urllib3", "ccxt", "websockets", "streamlit")]


def test_nothing_outside_the_tests_imports_the_verifier():
    hits = []
    for d, dirs, files in os.walk(APP):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            path = os.path.join(d, fn)
            if fn.endswith(".py") and path != os.path.join(APP, "core", "comparison_verifier.py"):
                if "comparison_verifier" in open(path, encoding="utf-8", errors="replace").read():
                    hits.append(os.path.relpath(path, APP).replace(os.sep, "/"))
    # approved (PAPER-WIRE): the offline paper-test verifier reuses its primitives and is the one allowed importer
    # approved (P5A): the two-phase verifier reuses the same primitives; nothing outside the tests imports it
    assert hits in ([], ["core/paper_verify.py"], ["core/paper_access_verify.py", "core/paper_verify.py"])


def test_live_trading_is_still_locked():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
