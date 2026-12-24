"""Automated exploration research (research/auto_explore.py): synthetic fixture panels only, offline.

No test reads the real files in data/historical. Fixture CSVs use the on-disk format and made-up prices.
"""
import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *rel.split("/")))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AE = _load("auto_explore_under_test", "research/auto_explore.py")
import experiment_registry as XR  # noqa: E402  (the same module object auto_explore accepts permits from)

MAIN = ["BTCUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT"]
HOLD = ["DDDUSDT", "EEEUSDT"]
SMALL = {
    "breakout": (("entry_n", "exit_n", "btc"), [(20, 10, 0), (50, 25, 0), (50, 25, 1)],
                 {"entry_n": (10, 60), "exit_n": (5, 60), "btc": (0, 1)}),
    "ma_cross": (("fast", "slow", "btc"), [(10, 50, 0)], {"fast": (5, 20), "slow": (40, 80), "btc": (0, 1)}),
    "rsi_dip": (("n", "lo", "hi", "trend"), [(5, 30, 60, 0)],
                {"n": (2, 10), "lo": (10, 35), "hi": (55, 70), "trend": (0, 1)}),
}


@pytest.mark.parametrize("scope", ["scheduled", "scheduled_child", "practitioner_default"])
def test_trend_comparison_refuses_other_explorer_modes_before_any_state_write(tmp_path, monkeypatch, scope):
    scheduled = tmp_path / "scheduled"
    comparison = tmp_path / "comparison"
    monkeypatch.setattr(AE, "PRACTITIONER_STATE", str(comparison))
    monkeypatch.setattr(XR, "DEFAULT_SOURCES", (
        {"kind": "auto_explore_register", "path": str(scheduled / "register.jsonl")},
    ))
    root = {"scheduled": scheduled, "scheduled_child": scheduled / "child",
            "practitioner_default": comparison}[scope]
    explorer = AE.Explorer(str(root), device="cpu")
    with pytest.raises(AE.ExploreError, match="separate from the scheduled|requires --practitioner-trend"):
        explorer.run_cycle(practitioner_trend=scope != "practitioner_default")
    assert not root.exists()


@pytest.mark.parametrize("practitioner", [False, True])
def test_trend_comparison_refuses_mixing_existing_trials_before_opening_data(tmp_path, monkeypatch, practitioner):
    explorer = AE.Explorer(str(tmp_path), device="cpu")
    family, values = ("breakout", (20, 10, 0)) if practitioner else ("ewmac", (16, 64))
    explorer.register.append({"kind": "trial", **AE.make_spec(family, values)})
    before = explorer.register.lines()
    monkeypatch.setattr(explorer, "_open", lambda: pytest.fail("a mixed cycle opened data"))
    with pytest.raises(AE.ExploreError, match="outside its fixed comparison|requires --practitioner-trend"):
        explorer.run_cycle(practitioner_trend=practitioner)
    assert explorer.register.lines() == before


def write_csv(path, seed, start="2018-06-01", end="2025-03-01", poison=False):
    """A seeded random walk in the on-disk CSV format. ``poison`` replaces every bar from 2025 with garbage."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D", tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.03, len(days))))
    u = rng.random((len(days), 3))
    lines = [AE.CSV_HEADER]
    for i, d in enumerate(days):
        if poison and d.year >= 2025:
            lines.append(f"{d:%Y-%m-%d}T00:00:00Z,not-a-number,POISON,POISON,POISON,POISON,POISON,0,0")
            continue
        o = float(close[i - 1] if i else close[0])
        c = float(close[i])
        hi, lo = float(max(o, c) * (1 + 0.01 * u[i, 0])), float(min(o, c) * (1 - 0.01 * u[i, 1]))
        vol = float(1e6 * (0.5 + u[i, 2]))
        lines.append(f"{d:%Y-%m-%d}T00:00:00Z,{int(d.timestamp() * 1000)},{o!r},{hi!r},{lo!r},{c!r},{vol!r},"
                     f"{vol * c!r},1000")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def make_data(folder, poison=False):
    os.makedirs(folder, exist_ok=True)
    for i, s in enumerate(MAIN + HOLD):
        write_csv(os.path.join(folder, f"{s}_1d.csv"), seed=100 + i, poison=poison)
    return folder


def explorer(state, data, **kw):
    return AE.Explorer(str(state), str(data), main=MAIN, holdout=HOLD, device="cpu", **kw)


@pytest.fixture(scope="module")
def small_families():
    mp = pytest.MonkeyPatch()
    mp.setattr(AE, "FAMILIES", SMALL)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def cycle(tmp_path_factory, small_families):
    base = tmp_path_factory.mktemp("auto_explore")
    data = make_data(str(base / "data"))
    doc = explorer(base / "state", data).run_cycle("fixture-1", random_trials=2)
    return {"base": base, "data": data, "state": str(base / "state"), "doc": doc}


def copy_of(cycle, tmp_path):
    shutil.copytree(cycle["state"], str(tmp_path / "state"))
    shutil.copytree(cycle["data"], str(tmp_path / "data"))
    return str(tmp_path / "state"), str(tmp_path / "data")


def xr_manifest(spec, protocol_id):
    return {"schema": XR.SCHEMA, "kind": "experiment", "hypothesis": "synthetic test trial",
            "experiment_kind": "specialist", "family": spec["family"], "params": spec["params"],
            "universe": "fixture", "code_hashes": {"research/auto_explore.py": "under test"},
            "data_fingerprints": {"panel": "synthetic fixture"}, "feature_version": "auto_explore v1",
            "data_role": XR.SYNTHETIC, "data_window": {"from": "2019-01-01", "to": "2024-12-31"},
            "selection_rule": "none (a test)", "costs": {"frozen": True}, "protocol_id": protocol_id,
            "evidence_class": XR.EXPLORATORY}


XR_PROTOCOL = {"schema": XR.SCHEMA, "kind": "protocol", "name": "fixture", "gates": {"none": True},
               "statistical_procedure": "none (a test)", "multiplicity": "none", "effective_trials_method": None,
               "costs": {"frozen": True}, "validation_windows": [], "approved_by": "test",
               "approval_ref": "tests/test_auto_explore.py"}


def xr_permits(root, specs):
    """Unified-registry permits for synthetic test specs: each is registered first, as every evaluation must be."""
    reg = XR.Registry(str(root))
    reg.init()
    pid = reg.view().protocol_heads.get("fixture") or reg.register_protocol(XR_PROTOCOL)["protocol_id"]
    out = {}
    for spec in specs:
        e = reg.register_experiment(xr_manifest(spec, pid))
        out[spec["spec_hash"]] = reg.issue_permit(e["exp_id"])
    return out


# ------------------------------------------------------------------------------------------------ data boundary
def test_the_exploration_boundary_is_rl1s_and_ends_the_day_before_the_consumed_window():
    from core.research_engine import datasets as RD
    hyp = _load("hypotheses_for_auto_explore_test", "research/hypotheses.py")
    assert AE.EXPLORATION_END == RD.EXPLORATION_END == "2024-12-31"
    assert hyp.FORBIDDEN_DATA_FROM == RD.CONSUMED_FROM == "2025-01-01"
    assert AE.VAL[1] == "2025-01-01" and AE.DEV[1] == AE.VAL[0]


def test_bars_after_2024_are_never_parsed(tmp_path):
    clean, poisoned = make_data(str(tmp_path / "clean")), make_data(str(tmp_path / "poison"), poison=True)
    a, ia = AE.load_panel(clean, MAIN + HOLD)
    b, ib = AE.load_panel(poisoned, MAIN + HOLD)                # garbage from 2025 on: reading stops before it
    assert ia["fingerprint"] == ib["fingerprint"]
    for s in MAIN + HOLD:
        assert str(a[s].index[-1].date()) == "2024-12-31" and a[s].equals(b[s])


def test_a_malformed_exploration_bar_is_refused(tmp_path):
    data = make_data(str(tmp_path / "d"))
    path = os.path.join(data, "AAAUSDT_1d.csv")
    lines = open(path, encoding="utf-8").read().split("\n")
    lines[500] = lines[500].replace(lines[500].split(",")[3], "0.0000001")      # high below open and close
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    with pytest.raises(AE.ExploreError, match="inconsistent bar"):
        AE.load_panel(data, MAIN)


# ------------------------------------------------------------------------------------------------ causality
def test_every_rule_signal_and_feature_uses_only_past_and_current_bars(tmp_path):
    panel, _ = AE.load_panel(make_data(str(tmp_path / "d")), MAIN)
    df, btc = panel["AAAUSDT"], panel["BTCUSDT"]["Close"]
    cut = pd.Timestamp("2022-06-30", tz="UTC")
    short, btc_short = df.loc[:cut], btc.loc[:cut]
    cases = [("breakout", {"entry_n": 50, "exit_n": 25, "btc": 1}), ("ma_cross", {"fast": 10, "slow": 50, "btc": 1}),
             ("momentum", {"lookback": 60, "thr_pct": 10, "btc": 1}),
             ("rsi_dip", {"n": 5, "lo": 30, "hi": 60, "trend": 1})]
    for fam, p in cases:
        full = AE.rule_signals(fam, p, df, AE.btc_regime(btc))
        part = AE.rule_signals(fam, p, short, AE.btc_regime(btc_short))
        for x, y in zip(full, part):
            assert x.loc[:cut].equals(y), fam                   # later bars never change an earlier decision
        assert full[0].any() and full[1].any(), fam
    assert AE.features(df, btc).loc[:cut].equals(AE.features(short, btc_short))
    assert AE.atr14(df).loc[:cut].equals(AE.atr14(short))


def test_the_model_family_trains_only_on_bars_before_each_test_year(tmp_path):
    pytest.importorskip("xgboost")
    panel, _ = AE.load_panel(make_data(str(tmp_path / "d")), MAIN + HOLD)
    p = {"horizon": 10, "thr_pct": 55}
    ent, ex = AE.gbm_signals(p, panel, MAIN, panel["BTCUSDT"]["Close"], "cpu")
    first_test_day = pd.Timestamp("2021-01-01", tz="UTC")
    assert not any(e.loc[:first_test_day - pd.Timedelta(days=1)].any() for e in ent.values())
    changed = {s: df.copy() for s, df in panel.items()}
    late = pd.Timestamp("2024-01-01", tz="UTC")
    for s in changed:                                           # rewrite 2024: nothing decided earlier may move
        changed[s].loc[late:, ["Open", "High", "Low", "Close"]] *= 3.0
    ent2, ex2 = AE.gbm_signals(p, changed, MAIN, changed["BTCUSDT"]["Close"], "cpu")
    before = late - pd.Timedelta(days=1)
    for s in panel:
        assert ent[s].loc[:before].equals(ent2[s].loc[:before]) and ex[s].loc[:before].equals(ex2[s].loc[:before])
    assert set(HOLD).isdisjoint(MAIN)                           # the holdout coins are predicted, never trained on


# ------------------------------------------------------------------------------------------------ generator
def test_the_generator_is_deterministic_and_never_repeats_a_spec():
    a, b, c = AE.generate("k1", 25), AE.generate("k1", 25), AE.generate("k2", 25)
    assert a == b and len({s["spec_hash"] for s in a}) == len(a)
    grid = AE.generate("anything", 0)
    assert a[:len(grid)] == grid == c[:len(grid)] and len(a) == len(grid) + 25
    assert [s["spec_hash"] for s in a[len(grid):]] != [s["spec_hash"] for s in c[len(grid):]]
    t50 = AE.make_spec("breakout", (50, 25, 0))
    assert t50["spec_hash"] in {s["spec_hash"] for s in grid}   # the frozen T50 rule is one of the counted trials
    assert AE.make_spec("ma_cross", (50, 20, 0)) is None and AE.make_spec("rsi_dip", (5, 70, 60, 0)) is None
    for s in a:
        names = AE.FAMILIES[s["family"]][0]
        assert list(s["params"]) == list(names) and all(isinstance(v, int) for v in s["params"].values())


# ------------------------------------------------------------------------------------------------ a whole cycle
def test_every_trial_is_registered_before_any_trial_is_run(cycle):
    entries = AE.Register(cycle["state"]).entries()             # raises if the chain is broken
    kinds = [e["kind"] for e in entries]
    n = kinds.count("trial")
    assert n == 7 and kinds == ["trial"] * n + ["result"] * n   # 5 grid specs + 2 seeded draws
    assert [e["trial_id"] for e in entries[:n]] == [f"EXP-{i:06d}" for i in range(1, n + 1)]
    assert len({e["spec_hash"] for e in entries[:n]}) == n
    doc = cycle["doc"]
    assert doc["status"] == "CYCLE_COMPLETE" and doc["trials_total"] == n and doc["registered_this_cycle"] == n
    assert doc["research_only"] is True and "Not confirmatory evidence" in doc["label"]


def test_results_carry_the_pins_and_stay_inside_the_windows(cycle):
    panel = json.load(open(os.path.join(cycle["state"], "panel.json"), encoding="utf-8"))
    assert panel["last_bar_allowed"] == "2024-12-31" and set(panel["last"].values()) == {"2024-12-31"}
    for tid in sorted(os.listdir(os.path.join(cycle["state"], "trials"))):
        t = json.load(open(os.path.join(cycle["state"], "trials", tid), encoding="utf-8"))
        assert t["panel_fingerprint"] == panel["fingerprint"] and t["research_only"] is True
        assert t["main"]["dev"]["days"] == 1461 and t["main"]["val"]["days"] == 731
        assert len(t["returns"]["dev"]) == 1461 and len(t["returns"]["val"]) == 731
        assert t["main"]["dev"]["trades"] + t["main"]["val"]["trades"] == t["main"]["trades"]
        assert t["device"] is None and "holdout" in t and "halted_on" in t["as_configured"]


def test_every_registered_trial_counts_in_the_selection_statistics(cycle):
    ex = explorer(cycle["state"], cycle["data"])
    trials = ex.trials()
    rows, notes = AE.batch_statistics(trials)
    assert set(rows) == set(trials) and len(rows) == 7
    scored = [r for r in rows.values() if r["dsr"] is not None]
    assert scored and all(0.0 <= r["dsr"] <= 1.0 for r in scored)
    assert all(r["dsr_plus_prior_register"] <= r["dsr"] + 1e-12 for r in scored)   # more trials, harder bar
    for r in rows.values():                                     # a survivor has passed every gate
        assert not r["survivor"] or (r["gate_dev"] and r["gate_val"] and r["gate_holdout"])
    flat = dict(trials)
    first = sorted(flat)[0]
    flat[first] = json.loads(json.dumps(flat[first]))
    flat[first]["main"]["dev"]["sharpe_day"] = None             # a trial without trades still counts (Sharpe 0)
    rows2, _ = AE.batch_statistics(flat)
    assert len(rows2) == 7 and rows2[first]["dsr"] is None and not rows2[first]["survivor"]


def test_a_random_walk_panel_produces_no_survivor(cycle):
    assert cycle["doc"]["survivors"] == []                      # fixture prices are random walks: nothing to find
    md = open(os.path.join(cycle["state"], "reports", "cycle_fixture-1.md"), encoding="utf-8").read()
    assert "RESEARCH ONLY" in md and "Survivors (also pass VAL and the holdout coins): 0" in md


def test_a_repeat_writes_nothing_and_a_new_cycle_adds_only_new_specs(cycle, tmp_path, small_families):
    state, data = copy_of(cycle, tmp_path)

    def tree():
        return {os.path.join(d, f): os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(state) for f in fs
                if not f.endswith(".lock")}
    before = tree()
    doc = explorer(state, data).run_cycle("fixture-1", random_trials=2)
    assert doc["status"] == "ALREADY_REPORTED" and doc["registered_this_cycle"] == 0 and tree() == before
    doc2 = explorer(state, data).run_cycle("fixture-2", random_trials=3)
    assert doc2["status"] == "CYCLE_COMPLETE" and doc2["registered_this_cycle"] == 3 and doc2["trials_total"] == 10
    assert doc2["ran_this_cycle"] == 3


def test_an_interrupted_cycle_resumes_without_rerunning_finished_trials(cycle, tmp_path, small_families):
    state, data = copy_of(cycle, tmp_path)
    reg = os.path.join(state, "register.jsonl")
    lines = open(reg, "rb").read().decode().split("\n")
    open(reg, "wb").write(("\n".join(lines[:9]) + "\n").encode())      # 7 trials + 2 results: 5 results lost
    for name in ("EXP-000006.json", "EXP-000007.json"):
        os.remove(os.path.join(state, "trials", name))                 # and two trials never finished
    shutil.rmtree(os.path.join(state, "reports"))
    doc = explorer(state, data).run_cycle("fixture-1", random_trials=2)
    assert doc["status"] == "CYCLE_COMPLETE" and doc["ran_this_cycle"] == 2 and doc["registered_this_cycle"] == 0
    assert explorer(state, data).verify()["ok"]
    assert doc["table"] == cycle["doc"]["table"]


def test_verify_recomputes_everything_and_catches_changes(cycle, tmp_path, small_families):
    state, data = copy_of(cycle, tmp_path)
    v = explorer(state, data).verify()
    assert v["ok"] and v["trials"] == v["recomputed"] == 7 and v["problems"] == []
    path = os.path.join(state, "trials", "EXP-000002.json")
    t = json.load(open(path, encoding="utf-8"))
    t["main"]["dev"]["return_pct"] += 1.0
    open(path, "w", encoding="utf-8", newline="\n").write(json.dumps(t, sort_keys=True, separators=(",", ":")) + "\n")
    bad = explorer(state, data).verify()
    assert not bad["ok"] and "does not match the register" in bad["problems"][0]


def test_changed_data_or_a_changed_universe_is_refused(cycle, tmp_path, small_families):
    state, data = copy_of(cycle, tmp_path)
    path = os.path.join(data, "BBBUSDT_1d.csv")
    lines = open(path, encoding="utf-8").read().split("\n")
    p = lines[900].split(",")
    p[6] = repr(float(p[6]) + 1.0)                                      # one volume figure in 2020
    lines[900] = ",".join(p)
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    with pytest.raises(AE.ExploreError, match="panel.json differs"):
        explorer(state, data).run_cycle("fixture-3")
    assert not explorer(state, data).verify()["ok"]
    state2, data2 = copy_of(cycle, tmp_path / "second")
    with pytest.raises(AE.ExploreError, match="PROTOCOL.json differs"):
        AE.Explorer(state2, data2, main=MAIN[:3], holdout=HOLD, device="cpu").run_cycle("fixture-3")


def test_a_broken_register_chain_is_refused(cycle, tmp_path, small_families):
    state, data = copy_of(cycle, tmp_path)
    reg = os.path.join(state, "register.jsonl")
    lines = open(reg, "rb").read().decode().split("\n")
    del lines[3]
    open(reg, "wb").write("\n".join(lines).encode())
    with pytest.raises(AE.ExploreError, match="chain broken"):
        explorer(state, data).run_cycle("fixture-1")


def test_state_inside_the_app_must_be_under_state(tmp_path, small_families):
    data = make_data(str(tmp_path / "d"))
    with pytest.raises(AE.ExploreError, match="state folder"):
        AE.Explorer(os.path.join(ROOT, "research", "_never_created"), data, main=MAIN, holdout=HOLD,
                    device="cpu").run_cycle("x")
    assert not os.path.exists(os.path.join(ROOT, "research", "_never_created"))


# ------------------------------------------------------------------------------------------------ isolation
def test_the_module_imports_nothing_that_trades_connects_or_holds_credentials():
    src = open(os.path.join(ROOT, "research", "auto_explore.py"), encoding="utf-8").read()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    allowed = {"__future__", "argparse", "hashlib", "json", "math", "os", "sys", "numpy", "pandas", "portfolio",
               "core.indicators", "core.research_engine.jobs", "core.risk_manager", "core.stats", "torch", "xgboost",
               "experiment_registry"}
    assert mods <= allowed, mods - allowed
    for word in ("requests", "urllib", "socket", "ccxt", "trade_execution", "paper_trader", "api_key", "secret",
                 "market_intake", "paper_access", "hypotheses.py"):
        assert word not in src, word


def test_nothing_outside_the_tests_imports_the_module():
    """It uses the statistics library, which no trading or live path may reach (tests/test_research_stats.py)."""
    import re
    users = []
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            # the nightly wrapper names the file only to start it as a child process; it imports nothing from it
            # (tests/test_auto_explore_task.py checks its imports are standard library only)
            if fn.endswith(".py") and fn not in ("auto_explore.py", "auto_explore_task.py"):
                src = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if re.search(r"^\s*(from|import)\s+(research\.)?auto_explore\b|[\"']auto_explore\.py[\"']", src, re.M):
                    users.append(os.path.relpath(os.path.join(d, fn), ROOT))
    # the one allowed user: the I8-lite forward study reuses the specialist signals and book unchanged. Nothing
    # outside the tests imports it (tests/test_forward_enrol.py checks), so no trading or live path reaches this
    # module through it
    assert users == [os.path.join("research", "forward_enrol.py")]


def test_the_frozen_rules_are_read_not_copied():
    rk, co, main, universe = AE.frozen_rules()
    proto, sha = AE.protocol(main, [s for s in universe if s not in main])
    assert proto["risk"] == rk and proto["costs"] == co and len(main) == 9 and len(universe) == 25
    assert proto["risk"]["max_open_positions"] == 3 and proto["costs"]["fee_per_side"] == 0.002
    assert sha == AE.protocol(main, [s for s in universe if s not in main])[1]


# ------------------------------------------------------------------------------------------------ wider universe
def test_a_point_in_time_universe_only_allows_entries_while_a_coin_is_a_member(tmp_path, small_families):
    BU = _load("build_universe_for_auto_explore_test", "research/build_universe.py")
    data = make_data(str(tmp_path / "data"))
    upath = str(tmp_path / "UNIVERSE.json")
    assert BU.main(["--data-dir", data, "--out", upath, "--top", "3"]) == 0
    u = json.load(open(upath, encoding="utf-8"))
    ex = AE.Explorer(str(tmp_path / "state"), data, device="cpu", universe_file=upath)
    assert ex.main == u["main"] and ex.holdout == u["holdout"] and set(ex.main + ex.holdout) == set(u["membership"])
    panel, _ = AE.load_panel(data, ex.main + ex.holdout)
    masked = AE.Evaluator(panel, ex.main, ex.holdout, "cpu", ex.membership)
    free = AE.Evaluator(panel, ex.main, ex.holdout, "cpu")
    spec = AE.make_spec("breakout", (20, 10, 0))
    ent_m, ex_m = masked.signals(spec)
    ent_f, ex_f = free.signals(spec)
    dropped = 0
    for s in panel:
        member = pd.Series(False, index=panel[s].index)
        for a, b in u["membership"][s]:
            member |= (panel[s].index >= pd.Timestamp(a, tz="UTC")) & (panel[s].index < pd.Timestamp(b, tz="UTC"))
        assert not ent_m[s][~member].any() and ent_m[s].equals(ent_f[s] & member)
        assert ex_m[s].equals(ex_f[s])                          # exits are never masked
        assert not ent_m[s].loc[:pd.Timestamp("2019-03-31", tz="UTC")].any()    # no members before the first ranking
        dropped += int((ent_f[s] & ~member).sum())
    assert dropped > 0                                          # the mask really removed some entry signals
    doc = ex.run_cycle("universe-1")
    assert doc["status"] == "CYCLE_COMPLETE" and doc["trials_total"] == 5
    proto = json.load(open(os.path.join(str(tmp_path / "state"), "PROTOCOL.json"), encoding="utf-8"))
    pit = proto["universe"]["point_in_time"]
    assert pit["rule"]["top"] == 3 and len(pit["file_sha256"]) == 64 and proto["universe"]["main"] == u["main"]
    assert AE.Explorer(str(tmp_path / "state"), data, device="cpu", universe_file=upath).verify()["ok"]
    with pytest.raises(AE.ExploreError, match="PROTOCOL.json differs"):      # the same folder without the universe
        AE.Explorer(str(tmp_path / "state"), data, main=u["main"], holdout=u["holdout"],
                    device="cpu").run_cycle("universe-2")


def test_the_default_protocol_has_no_point_in_time_section_and_a_bad_universe_file_is_refused(tmp_path):
    rk, co, main, universe = AE.frozen_rules()
    proto, _ = AE.protocol(main, [s for s in universe if s not in main])
    assert set(proto["universe"]) == {"main", "holdout"}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "something else", "main": ["AAAUSDT"]}), encoding="utf-8")
    with pytest.raises(AE.ExploreError, match="not a point-in-time universe"):
        AE.Explorer(str(tmp_path / "s"), str(tmp_path), universe_file=str(bad))


# ------------------------------------------------------------------------------------------------ relative strength
def test_relative_strength_ranks_the_strongest_eligible_coins_and_is_causal(tmp_path):
    panel, _ = AE.load_panel(make_data(str(tmp_path / "d")), MAIN + HOLD)
    btc_ok = AE.btc_regime(panel["BTCUSDT"]["Close"])
    p = {"lookback": 28, "top_k": 2, "btc": 0}
    ent, ex = AE.rs_signals(p, panel, btc_ok)
    day = pd.Timestamp("2021-06-30", tz="UTC")
    ret = {s: float(panel[s]["Close"].loc[day] / panel[s]["Close"].shift(28).loc[day] - 1) for s in panel}
    best = [s for s, r in sorted(ret.items(), key=lambda kv: (-kv[1], kv[0])) if r > 0][:2]
    assert sorted(s for s in panel if ent[s].loc[day]) == sorted(best)
    for s in panel:                                             # an entry is never an exit on the same close
        assert not (ent[s] & ex[s]).any()
    cut = pd.Timestamp("2022-03-31", tz="UTC")
    short = {s: df.loc[:cut] for s, df in panel.items()}
    ent2, ex2 = AE.rs_signals(p, short, AE.btc_regime(short["BTCUSDT"]["Close"]))
    for s in panel:
        assert ent[s].loc[:cut].equals(ent2[s]) and ex[s].loc[:cut].equals(ex2[s])
    filt, _ = AE.rs_signals({**p, "btc": 1}, panel, btc_ok)
    for s in panel:
        assert not (filt[s] & ~btc_ok.reindex(panel[s].index).fillna(False)).any()
        assert (filt[s] <= ent[s]).all()


def test_relative_strength_ranks_only_members_of_a_point_in_time_universe(tmp_path):
    panel, _ = AE.load_panel(make_data(str(tmp_path / "d")), MAIN + HOLD)
    member = {s: pd.Series(s in ("AAAUSDT", "BBBUSDT"), index=df.index) for s, df in panel.items()}
    ent, ex = AE.rs_signals({"lookback": 28, "top_k": 3, "btc": 0}, panel, AE.btc_regime(panel["BTCUSDT"]["Close"]),
                            member)
    for s in panel:
        if s not in ("AAAUSDT", "BBBUSDT"):
            assert not ent[s].any() and ex[s].all()            # never eligible: never entered, always exiting
    assert ent["AAAUSDT"].any() and ent["BBBUSDT"].any()
    fresh = _load("auto_explore_fresh_copy", "research/auto_explore.py")   # AE.FAMILIES may be the small fixture set
    assert fresh.make_spec("relstrength", (28, 3, 1))["params"] == {"lookback": 28, "top_k": 3, "btc": 1}
    assert sum(s["family"] == "relstrength" for s in fresh.generate("any", 0)) == 16


def test_breadth_is_the_share_of_eligible_coins_above_their_average_and_only_gates_entries(tmp_path):
    panel, _ = AE.load_panel(make_data(str(tmp_path / "d")), MAIN + HOLD)
    b = AE.breadth(panel, 50)
    day = pd.Timestamp("2021-06-30", tz="UTC")
    ok = [s for s in panel if day in panel[s].index and len(panel[s].loc[:day]) >= 50]
    above = [s for s in ok if panel[s]["Close"].loc[day] > panel[s]["Close"].loc[:day].iloc[-50:].mean()]
    assert len(ok) >= 5 and b.loc[day] == pytest.approx(len(above) / len(ok))
    assert b.dropna().between(0, 1).all()
    cut = pd.Timestamp("2022-03-31", tz="UTC")                  # causal: later bars change nothing earlier
    assert AE.breadth({s: df.loc[:cut] for s, df in panel.items()}, 50).equals(b.loc[:cut])
    member = {s: pd.Series(s in ("AAAUSDT", "BBBUSDT"), index=df.index) for s, df in panel.items()}
    assert AE.breadth(panel, 50, member).isna().all()           # fewer than five eligible coins: no reading

    p = {"lookback": 28, "top_k": 2, "ma_n": 50, "min_pct": 60}
    ent, ex = AE.rs_breadth_signals(p, panel)
    base, base_ex = AE.rs_signals({"lookback": 28, "top_k": 2, "btc": 0}, panel, None)
    wide = b >= 0.60
    for s in panel:
        assert ent[s].equals(base[s] & wide.reindex(base[s].index).fillna(False).astype(bool))
        assert ex[s].equals(base_ex[s])
    assert any(ent[s].any() for s in panel) and any((base[s] & ~ent[s]).any() for s in panel)
    never, _ = AE.rs_breadth_signals({**p, "min_pct": 101}, panel)
    assert not any(never[s].any() for s in panel)
    fresh = _load("auto_explore_fresh_copy2", "research/auto_explore.py")
    assert fresh.make_spec("rs_breadth", (14, 3, 50, 65))["params"] == {"lookback": 14, "top_k": 3, "ma_n": 50,
                                                                         "min_pct": 65}
    assert sum(s["family"] == "rs_breadth" for s in fresh.generate("any", 0)) == 8


def test_the_regime_switch_uses_the_rule_of_the_day_and_is_causal(tmp_path):
    panel, _ = AE.load_panel(make_data(str(tmp_path / "d")), MAIN + HOLD)
    btc = panel["BTCUSDT"]["Close"]
    reg = AE.market_regime(btc, 15)
    ma = btc.rolling(100).mean()
    assert set(reg.unique()) == {"up", "flat", "down"}          # the fixture market shows all three
    assert (reg.iloc[:99] == "down").all()                      # no average yet: nothing is assumed
    assert ((reg == "up") == ((btc > ma) & ma.notna())).all()
    assert ((reg == "flat") == ((btc <= ma) & (btc >= ma * 0.85))).all()
    p = {"lookback": 28, "top_k": 2, "dip_n": 5, "dip_lo": 30, "band_pct": 15}
    ent, ex = AE.regime_switch_signals(p, panel, btc)
    rs_ent, rs_ex = AE.rs_signals({"lookback": 28, "top_k": 2, "btc": 0}, panel, None)
    used = {"up": 0, "flat": 0}
    for s in panel:
        r = reg.reindex(panel[s].index).fillna("down")
        x = AE.rsi(panel[s]["Close"], 5)
        up, flat, down = r == "up", r == "flat", r == "down"
        assert ent[s][up].equals(rs_ent[s][up]) and ex[s][up].equals(rs_ex[s][up])
        assert ent[s][flat].equals((x < 30).fillna(False)[flat])
        assert ex[s][flat].equals((x > AE.REGIME_DIP_EXIT_RSI).fillna(False)[flat])
        assert not ent[s][down].any() and ex[s][down].all()
        used["up"] += int(ent[s][up].sum())
        used["flat"] += int(ent[s][flat].sum())
    assert used["up"] and used["flat"]                          # both rules really fire
    cut = pd.Timestamp("2022-03-31", tz="UTC")
    short = {s: df.loc[:cut] for s, df in panel.items()}
    ent2, ex2 = AE.regime_switch_signals(p, short, short["BTCUSDT"]["Close"])
    for s in panel:
        assert ent[s].loc[:cut].equals(ent2[s]) and ex[s].loc[:cut].equals(ex2[s])
    fresh = _load("auto_explore_fresh_copy3", "research/auto_explore.py")
    assert sum(s["family"] == "regime_switch" for s in fresh.generate("any", 0)) == 8


def test_the_combined_trend_signal_is_causal_and_trains_only_on_returns_already_known(tmp_path):
    panel, _ = AE.load_panel(make_data(str(tmp_path / "d")), MAIN + HOLD)
    btc_ok = AE.btc_regime(panel["BTCUSDT"]["Close"])
    days, coins, x = AE.trend_panel(panel)
    assert coins == sorted(panel) and x.shape == (len(days), 6, len(AE.TREND_MA) + len(AE.TREND_VOLUME) + 3)
    assert np.nanmin(x) == -0.5 and np.nanmax(x) == 0.5
    assert np.isnan(x[:49]).all() and not np.isnan(x[250:]).any()      # 50 bars of history before a coin counts
    day = pd.Timestamp("2021-06-30", tz="UTC")
    i = list(days).index(day)
    ma20 = {s: float(panel[s]["Close"].loc[day] / panel[s]["Close"].loc[:day].iloc[-20:].mean() - 1) for s in coins}
    order = sorted(coins, key=lambda s: ma20[s])
    assert [coins[j] for j in np.argsort(x[i, :, AE.TREND_MA.index(20)])] == order
    member = {s: pd.Series(s in ("AAAUSDT", "BBBUSDT"), index=df.index) for s, df in panel.items()}
    assert np.isnan(AE.trend_panel(panel, member)[2]).all()          # fewer than five eligible coins: no reading

    p = {"horizon": 7, "top_k": 2, "window": 730, "btc": 0}
    cache = {}
    ent, ex = AE.trend_combo_signals(p, panel, MAIN, btc_ok, cache=cache)
    again = AE.trend_combo_signals(p, panel, MAIN, btc_ok, cache=cache)  # the cache changes nothing
    first = min(e.index[e.to_numpy()][0] for e in ent.values() if e.any())
    assert first >= panel["BTCUSDT"].index[0] + pd.Timedelta(days=AE.TREND_MIN_ROWS // len(MAIN) + 50)
    for s in panel:
        assert ent[s].equals(again[0][s]) and ex[s].equals(again[1][s])
        assert not (ent[s] & ex[s]).any()                            # an entry is never an exit on the same close
        assert ent[s].index.equals(panel[s].index)
    per_day = pd.DataFrame(ent).sum(axis=1)
    assert per_day.max() <= 2 and per_day.sum() > 100
    cut = pd.Timestamp("2022-03-31", tz="UTC")                       # later bars change nothing earlier
    short = {s: df.loc[:cut] for s, df in panel.items()}
    ent2, ex2 = AE.trend_combo_signals(p, short, MAIN, AE.btc_regime(short["BTCUSDT"]["Close"]))
    for s in panel:
        assert ent[s].loc[:cut].equals(ent2[s]) and ex[s].loc[:cut].equals(ex2[s])
    filt, _ = AE.trend_combo_signals({**p, "btc": 1}, panel, MAIN, btc_ok, cache=cache)
    for s in panel:
        assert not (filt[s] & ~btc_ok.reindex(panel[s].index).fillna(False)).any() and (filt[s] <= ent[s]).all()
    none, out = AE.trend_combo_signals({**p, "window": 100}, panel, MAIN, btc_ok, cache=cache)
    assert not any(e.any() for e in none.values()) and all(e.all() for e in out.values())   # too little to fit on
    fresh = _load("auto_explore_fresh_copy4", "research/auto_explore.py")
    assert fresh.make_spec("trend_combo", (7, 3, 730, 1))["params"] == {"horizon": 7, "top_k": 3, "window": 730,
                                                                        "btc": 1}
    assert sum(s["family"] == "trend_combo" for s in fresh.generate("any", 0)) == 8


def test_the_combined_trend_signal_never_reads_a_return_that_was_not_yet_known(tmp_path):
    """Change every close from a month start on: the scores of that month (fitted on earlier returns only, read from
    that day's own bars) may change with the bars, but the fit used for it must not. Checked through the signals of
    the days before the change, and through the fitted month itself when only LATER days are changed."""
    panel, _ = AE.load_panel(make_data(str(tmp_path / "d")), MAIN + HOLD)
    btc_ok = AE.btc_regime(panel["BTCUSDT"]["Close"])
    p = {"horizon": 14, "top_k": 2, "window": 730, "btc": 0}
    ent, ex = AE.trend_combo_signals(p, panel, MAIN, btc_ok)
    start, end = pd.Timestamp("2022-06-01", tz="UTC"), pd.Timestamp("2022-06-30", tz="UTC")
    later = {}
    for j, (s, df) in enumerate(panel.items()):                      # scramble every bar after June 2022
        d = df.copy()
        k = d.index > end
        d.loc[k, ["Open", "High", "Low", "Close"]] = d.loc[k, ["Open", "High", "Low", "Close"]] * (1.5 + 0.2 * j)
        later[s] = d
    ent2, ex2 = AE.trend_combo_signals(p, later, MAIN, btc_ok)
    for s in panel:                                                  # June itself is untouched, fit and scores
        assert ent[s].loc[:end].equals(ent2[s].loc[:end]) and ex[s].loc[:end].equals(ex2[s].loc[:end])
    assert any(ent[s].loc[start:end].any() for s in panel)


# ------------------------------------------------------------------------------------------------ gate amendments
def test_a_gate_amendment_is_recorded_applied_and_audited(cycle, tmp_path, small_families):
    state, data = copy_of(cycle, tmp_path)
    ex = explorer(state, data)
    assert ex.gates() == ({"dev_deflated_sharpe_min": 0.95, "val_holm_alpha": 0.05}, [])
    old_report = open(os.path.join(state, "reports", "cycle_fixture-1.json"), "rb").read()
    protocol_before = open(os.path.join(state, "PROTOCOL.json"), "rb").read()
    for bad in ((0.3, 0.2), (0.8, 0.9), (True, 0.2)):
        with pytest.raises(AE.ExploreError):
            ex.amend_gates(*bad, reason="owner accepts an 80% chance")
    with pytest.raises(AE.ExploreError, match="reason"):
        ex.amend_gates(0.8, 0.2, reason="short")
    res = ex.amend_gates(0.8, 0.2, reason="owner accepts an 80% chance of success instead of 95%")
    assert res["status"] == "AMENDED" and res["previous"]["dev_deflated_sharpe_min"] == 0.95
    with pytest.raises(AE.ExploreError, match="already in force"):
        ex.amend_gates(0.8, 0.2, reason="owner accepts an 80% chance of success instead of 95%")
    g, amendments = ex.gates()
    assert g == {"dev_deflated_sharpe_min": 0.8, "val_holm_alpha": 0.2} and len(amendments) == 1
    entries = AE.Register(state).entries()
    assert entries[-1]["kind"] == "amendment" and sum(e["kind"] == "trial" for e in entries) == 7
    doc = ex.run_cycle("fixture-amended")
    assert doc["status"] == "CYCLE_COMPLETE" and doc["registered_this_cycle"] == 0
    assert doc["gates_in_force"]["dev_deflated_sharpe_min"] == 0.8 and doc["gate_amendments"] == amendments
    rows, _ = AE.batch_statistics(ex.trials(), g)
    assert set(doc["passed_dev_gate"]) == {t for t, r in rows.items() if r["gate_dev"]}
    assert all((r["dsr"] or 0) >= 0.8 for r in doc["table"] if r["gate_dev"])
    assert open(os.path.join(state, "reports", "cycle_fixture-1.json"), "rb").read() == old_report
    assert open(os.path.join(state, "PROTOCOL.json"), "rb").read() == protocol_before
    md = open(os.path.join(state, "reports", "cycle_fixture-amended.md"), encoding="utf-8").read()
    assert "Gate amendment" in md and "80% chance" in md and "Not used for any decision" in md
    assert explorer(state, data).verify()["ok"]


def test_effective_trial_counts_are_reported_but_never_gate(cycle):
    doc = cycle["doc"]
    eff = doc["effective_independent_trials"]
    assert eff["used_for_gates"] is False
    assert 1.0 <= eff["participation_ratio"]["n"] <= 7 and 1.0 <= eff["mean_correlation"]["n"] <= 7
    for r in doc["table"]:
        assert r["gate_dev"] == ((r["dsr"] or 0) >= 0.95 and r["dev_trades"] >= AE.MIN_DEV_TRADES)
        if r["dsr"] is not None:
            assert "dsr_neff_participation_ratio" in r and "dsr_neff_mean_correlation" in r


# ------------------------------------------------------------------------------------------------ stress costs
def test_the_leading_trials_get_a_stress_cost_run_that_is_reported_but_never_gates(cycle, monkeypatch):
    doc = cycle["doc"]
    st = doc["stress_test"]
    assert st["used_for_gates"] is False and st["costs"] == {"fee_per_side": 0.004, "slippage": 0.002,
                                                             "stop_slippage": 0.005}
    assert set(st["results"]) == {r["trial_id"] for r in doc["table"]}      # 7 trials: all are in the top 10
    for s in st["results"].values():
        assert set(s) == {"return_pct", "dev_sharpe_annual", "val_sharpe_annual", "dev_return_pct",
                          "val_return_pct", "trades"}
    md = open(os.path.join(cycle["state"], "reports", "cycle_fixture-1.md"), encoding="utf-8").read()
    assert "Stress costs (reported only)" in md
    rows, _ = AE.batch_statistics(explorer(cycle["state"], cycle["data"]).trials())
    assert [r["trial_id"] for r in doc["table"] if r["gate_dev"]] == [t for t in
                                                                     [r["trial_id"] for r in doc["table"]]
                                                                     if rows[t]["gate_dev"]]
    ex = explorer(cycle["state"], cycle["data"])                # at the normal costs the stress run is the main book
    panel, _ = AE.load_panel(cycle["data"], MAIN + HOLD)
    ev = AE.Evaluator(panel, MAIN, HOLD, "cpu")
    rk, co, _, _ = AE.frozen_rules()
    monkeypatch.setattr(AE, "STRESS_COSTS", {"fee_per_side": co["fee_per_side"], "slippage": co["slippage"],
                                             "stop_slippage": co["stop_slippage"]})
    for tid, t in ex.trials().items():
        s = ev.stress(t["spec"], ex.permit(tid))
        assert s["return_pct"] == t["main"]["return_pct"] and s["trades"] == t["main"]["trades"]
        assert s["dev_sharpe_annual"] == t["main"]["dev"]["sharpe_annual"]


# ------------------------------------------------------------------------------------------------ fast engine
def _ragged_data(folder):
    """The fixture panel with a coin that has missing days and a coin that stops trading early."""
    data = make_data(folder)
    path = os.path.join(data, "BBBUSDT_1d.csv")
    lines = open(path, encoding="utf-8").read().split("\n")
    keep = [x for i, x in enumerate(lines) if i == 0 or not (700 <= i < 715 or i in (1200, 1201, 1500))]
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(keep))
    path = os.path.join(data, "DDDUSDT_1d.csv")
    lines = open(path, encoding="utf-8").read().split("\n")
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines[:1900]) + "\n")   # delisted in 2023
    return data


def test_the_fast_engine_is_bit_identical_to_the_frozen_portfolio_book(tmp_path):
    fresh = _load("auto_explore_fresh_copy_for_engine", "research/auto_explore.py")
    panel, info = fresh.load_panel(_ragged_data(str(tmp_path / "d")), MAIN + HOLD)
    assert info["missing_days"]["BBBUSDT"] == 18 and info["last"]["DDDUSDT"] < "2024-01-01"
    fast = fresh.Evaluator(panel, MAIN, HOLD, "cpu")
    ref = fresh.Evaluator(panel, MAIN, HOLD, "cpu", engine="reference")
    for ev in (fast, ref):                                      # tight test limits, so halts and daily-loss
        ev.rk = {**ev.rk, "max_drawdown_pct": 0.01, "max_daily_loss_pct": 0.002}    # refusals really occur
    specs = [("breakout", (20, 10, 0)), ("breakout", (50, 25, 1)), ("ma_cross", (10, 50, 0)),
             ("momentum", (20, 10, 0)), ("rsi_dip", (5, 30, 60, 0)), ("rsi_dip", (2, 10, 60, 1)),
             ("relstrength", (28, 2, 0))]
    halted = trades = 0
    for fam, values in specs:
        spec = fresh.make_spec(fam, values)
        ent, ex = fast.signals(spec)
        for coins in (MAIN, HOLD):
            for halt in (False, True):                          # without the halt, and exactly as configured
                a, _, _ = fast._book(coins, ent, ex, halt)
                b, _, _ = ref._book(coins, ent, ex, halt)
                assert a.equity.equals(b.equity) and a.exposure.equals(b.exposure) and a.n_open.equals(b.n_open)
                assert a.trades.equals(b.trades) and list(a.trades.columns) == list(b.trades.columns)
                assert a.halted_on == b.halted_on and a.equity.index.equals(b.equity.index)
                halted += a.halted_on is not None
                trades += len(a.trades)
        p = xr_permits(tmp_path / "xr", [spec])[spec["spec_hash"]]
        assert fresh.canonical(fast.run(spec, p)) == fresh.canonical(ref.run(spec, p)), fam
    assert halted > 0 and trades > 500                          # the comparison covered halts and many trades
    assert len(fast._prepared) == 2                             # prepared once per set of coins, then reused
    with pytest.raises(fresh.ExploreError, match="engine"):
        fresh.Evaluator(panel, MAIN, HOLD, "cpu", engine="quick")
    ent, ex = fast.signals(fresh.make_spec("breakout", (20, 10, 0)))
    ent["AAAUSDT"] = ent["AAAUSDT"].iloc[5:]                    # signals not aligned with the coin's bars
    with pytest.raises(fresh.ExploreError, match="indexed like"):
        fast._book(MAIN, ent, ex, False)


def test_verify_also_recomputes_a_sample_with_the_frozen_book(cycle, tmp_path, small_families):
    state, data = copy_of(cycle, tmp_path)
    v = explorer(state, data).verify()
    assert v["ok"] and v["engine"] == "fast" and v["also_recomputed_with_the_frozen_book"] == 1     # trial 1 of 7
    r = AE.Explorer(state, data, main=MAIN, holdout=HOLD, device="cpu", engine="reference").verify()
    assert r["ok"] and r["engine"] == "reference" and r["recomputed"] == 7      # stored results match both engines
    again = AE.Explorer(str(tmp_path / "ref"), data, main=MAIN, holdout=HOLD, device="cpu",
                        engine="reference").run_cycle("fixture-1", random_trials=2)
    assert again["table"] == cycle["doc"]["table"]              # a whole cycle through the frozen book: same report


# ------------------------------------------------------------------------------------------------ 4-hour bars
def write_csv_4h(path, seed, start="2018-06-01", end="2025-03-01", poison=False):
    """As write_csv, on 4-hour bars."""
    rng = np.random.default_rng(seed)
    bars = pd.date_range(start, end, freq="4h", tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0.00005, 0.012, len(bars))))
    u = rng.random((len(bars), 3))
    lines = [AE.CSV_HEADER]
    for i, d in enumerate(bars):
        if poison and d.year >= 2025:
            lines.append(f"{d:%Y-%m-%dT%H}:00:00Z,not-a-number,POISON,POISON,POISON,POISON,POISON,0,0")
            continue
        o = float(close[i - 1] if i else close[0])
        c = float(close[i])
        hi, lo = float(max(o, c) * (1 + 0.004 * u[i, 0])), float(min(o, c) * (1 - 0.004 * u[i, 1]))
        vol = float(2e5 * (0.5 + u[i, 2]))
        lines.append(f"{d:%Y-%m-%dT%H}:00:00Z,{int(d.timestamp() * 1000)},{o!r},{hi!r},{lo!r},{c!r},{vol!r},"
                     f"{vol * c!r},1000")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def make_data_4h(folder, poison=False):
    """The daily fixture panel plus 4-hour files for the same coins."""
    make_data(folder)
    for i, s in enumerate(MAIN + HOLD):
        write_csv_4h(os.path.join(folder, f"{s}_4h.csv"), seed=200 + i, poison=poison)
    return folder


RANGE_SMALL = (("n", "k10", "target", "band_pct", "stop_mult"), [(30, 15, 0, 100, 4), (30, 15, 1, 100, 8)],
               {"n": (12, 60), "k10": (10, 30), "target": (0, 1), "band_pct": (5, 100), "stop_mult": (2, 12)})


def test_four_hour_bars_after_2024_are_never_parsed_and_a_bad_time_is_refused(tmp_path):
    path, clean = str(tmp_path / "AAAUSDT_4h.csv"), str(tmp_path / "clean.csv")
    write_csv_4h(path, seed=1, poison=True)
    kept = [x for x in open(path, encoding="utf-8").read().split("\n") if "POISON" not in x]
    open(clean, "w", encoding="utf-8", newline="\n").write("\n".join(kept))
    df, sha = AE.read_exploration_csv(path, "4h")
    assert str(df.index[-1]) == "2024-12-31 20:00:00+00:00" and df.index[1] - df.index[0] == pd.Timedelta(hours=4)
    assert AE.read_exploration_csv(clean, "4h")[1] == sha       # the poisoned 2025 lines were never read
    lines = open(path, encoding="utf-8").read().split("\n")
    bad = str(tmp_path / "bad.csv")
    open(bad, "w", encoding="utf-8", newline="\n").write("\n".join(
        x.replace("T16:00:00Z", "T17:00:00Z") if i == 5 else x for i, x in enumerate(lines)))
    with pytest.raises(AE.ExploreError, match="malformed 4h bar"):
        AE.read_exploration_csv(bad, "4h")
    open(bad, "w", encoding="utf-8", newline="\n").write("\n".join(lines[:5] + [lines[6], lines[5]] + lines[7:]))
    with pytest.raises(AE.ExploreError, match="increasing time order"):
        AE.read_exploration_csv(bad, "4h")
    with pytest.raises(AE.ExploreError, match="increasing day order"):
        AE.read_exploration_csv(path)                           # a 4-hour file is never taken for a daily one
    with pytest.raises(AE.ExploreError, match="no 4h history"):
        AE.load_panel(str(tmp_path), ["AAAUSDT", "MISSINGUSDT"], "4h")
    panel4, info4 = AE.load_panel(str(tmp_path), ["AAAUSDT"], "4h")
    assert info4["interval"] == "4h" and info4["missing_bars"] == {"AAAUSDT": 0}
    assert info4["last"]["AAAUSDT"] == "2024-12-31T20:00:00Z" and info4["symbols"]["AAAUSDT"] == sha


def test_on_four_hour_bars_the_book_is_the_frozen_book_apart_from_the_daily_loss_day(tmp_path):
    fresh = _load("auto_explore_fresh_copy_4h_book", "research/auto_explore.py")
    data = make_data_4h(str(tmp_path / "d"))
    panel, _ = fresh.load_panel(data, MAIN + HOLD)
    panel4, _ = fresh.load_panel(data, MAIN + HOLD, "4h")
    ev = fresh.Evaluator(panel, MAIN, HOLD, "cpu", panel4=panel4)
    prep_days = fresh.PreparedBook({s: panel[s] for s in MAIN}, "2019-01-01", "2025-01-01")
    assert all(prep_days.day_end)                               # daily bars: every bar ends its day
    same = differ = trades = halted = 0
    for values in ((30, 15, 0, 100, 4), (20, 10, 1, 100, 3)):
        spec = fresh.make_spec("range_4h", values)
        ent, ex = ev.signals(spec)
        stop = float(spec["params"]["stop_mult"])
        for loss in (1.0, 0.002):                               # out of reach, then tight enough to bind
            ev.rk = {**ev.rk, "max_drawdown_pct": 0.02, "max_daily_loss_pct": loss}
            for coins in (MAIN, HOLD):
                for halt in (False, True):
                    a, ret, _ = ev._book(coins, ent, ex, halt, interval="4h", stop_atr=stop)
                    b = fresh.PF.simulate({s: panel4[s] for s in coins}, {s: ent[s] for s in coins},
                                          {s: ex[s] for s in coins}, {s: ev.four_hour()[1][s] for s in coins},
                                          fresh.DEV[0], fresh.VAL[1], ev._limits(halt), ev.costs, stop_atr=stop,
                                          capital=ev.capital, vol_cap=ev.vol_cap, close_at_end=True)
                    assert a.equity.index.equals(b.equity.index) and len(a.equity) == 6 * 2192
                    if loss == 1.0:                             # the frozen book, bar for bar
                        assert a.equity.equals(b.equity) and a.exposure.equals(b.exposure)
                        assert a.n_open.equals(b.n_open) and a.trades.equals(b.trades)
                        assert a.halted_on == b.halted_on
                        same += 1
                        trades += len(a.trades)
                        halted += a.halted_on is not None
                    else:
                        differ += not a.trades.equals(b.trades)
                    # scored on daily returns: the equity at the last bar of each UTC day, on the daily book's days
                    assert len(ret) == 2192 and list(ret.index) == prep_days.days
                    last = a.equity[a.equity.index.hour == 20]
                    assert np.allclose((1 + ret).cumprod().to_numpy(), last.to_numpy() / ev.capital, rtol=1e-12)
    assert same == 8 and trades > 400 and halted > 0
    assert differ > 0                                           # with a limit that binds, the day rule matters
    ref = fresh.Evaluator(panel, MAIN, HOLD, "cpu", engine="reference", panel4=panel4)
    spec = fresh.make_spec("range_4h", (30, 15, 0, 100, 4))     # no frozen 4-hour book: the reference engine runs
    ev.rk = ref.rk                                              # these trials with the same fast engine
    p = xr_permits(tmp_path / "xr", [spec])[spec["spec_hash"]]
    assert fresh.canonical(ref.run(spec, p)) == fresh.canonical(ev.run(spec, p))
    with pytest.raises(fresh.ExploreError, match="4-hour panel"):
        fresh.Evaluator(panel, MAIN, HOLD, "cpu").run(spec, p)


def test_a_daily_loss_is_measured_from_the_previous_utc_day_and_blocks_entries_until_the_day_is_over():
    fresh = _load("auto_explore_fresh_copy_4h_day", "research/auto_explore.py")
    idx = pd.date_range("2022-01-01", periods=18, freq="4h", tz="UTC")

    def frame(closes):
        c = np.array(closes, dtype=float)
        o = np.concatenate([[c[0]], c[:-1]])
        return pd.DataFrame({"Open": o, "High": np.maximum(o, c), "Low": np.minimum(o, c), "Close": c,
                             "Volume": 1e9}, index=idx)
    frames = {"AAAUSDT": frame([100, 100, 99.3, 98.6, 99.5] + [99.5] * 13), "BBBUSDT": frame([50.0] * 18)}
    atr = {"AAAUSDT": pd.Series(1.0, index=idx), "BBBUSDT": pd.Series(0.5, index=idx)}
    limits = fresh.RiskLimits(risk_per_trade=0.005, max_position_pct=0.10, max_exposure_pct=0.30,
                              max_open_positions=3, max_daily_loss_pct=0.001, max_drawdown_pct=1.0,
                              min_notional=1.0, max_cost_to_risk=0.25, kill_switch_file="")
    costs = fresh.PF.Costs(0.0, 0.0, 0.0)
    prep = fresh.PreparedBook(frames, "2022-01-01", "2022-01-04")
    assert [g for g, e in enumerate(prep.day_end) if e] == [5, 11, 17]
    none = pd.Series(False, index=idx)

    def run(b_signal_bar, frozen=False):
        ent = {"AAAUSDT": none.copy(), "BBBUSDT": none.copy()}
        ent["AAAUSDT"].iloc[0] = True                           # bought at the open of bar 1, 10% of the account
        ent["BBBUSDT"].iloc[b_signal_bar] = True
        ex = {s: none for s in frames}
        if frozen:
            res = fresh.PF.simulate(frames, ent, ex, atr, "2022-01-01", "2022-01-04", limits, costs, capital=10000.0)
        else:
            res = fresh.simulate_fast(prep, ent, ex, atr, limits, costs, capital=10000.0)
        b = res.trades[res.trades["pair"] == "BBBUSDT"]
        return res, (idx.get_loc(b["entry_day"].iloc[0]) if len(b) else None)

    res, _ = run(3)
    change = res.equity / 10000.0 - 1
    step = res.equity.pct_change().fillna(0.0)
    assert change.iloc[3] <= -0.001 < change.iloc[2]            # the day's loss passes the limit at bar 3 ...
    assert step.min() > -0.001                                  # ... though no single bar lost that much ...
    assert change.iloc[4] > -0.001                              # ... and bar 4 recovers to within the limit
    assert run(3)[1] is None                                    # measured from the day's start, not bar to bar
    assert run(4)[1] is None                                    # once hit, it holds although the loss recovered
    assert run(5)[1] is None                                    # ... through the last bar of that UTC day
    assert run(6)[1] == 7                                       # the next day starts clean: filled at the next open
    assert run(2)[1] == 3                                       # before the limit was reached: a normal entry
    assert run(3, frozen=True)[1] == 4                          # the frozen book's bar-by-bar rule would have bought


def test_the_range_rule_buys_low_only_in_a_flat_market_and_knows_only_completed_days(tmp_path):
    fresh = _load("auto_explore_fresh_copy_4h_rule", "research/auto_explore.py")
    data = make_data_4h(str(tmp_path / "d"))
    panel, _ = fresh.load_panel(data, MAIN + HOLD)
    panel4, _ = fresh.load_panel(data, MAIN + HOLD, "4h")
    btc = panel["BTCUSDT"]["Close"]
    flat, down = fresh.range_market(btc, 15)
    dev = btc / btc.rolling(100).mean() - 1
    assert not flat.iloc[:99].any() and not down.iloc[:99].any()        # no average yet: neither state
    assert flat.any() and down.any() and not (flat & down).any()
    assert (flat == (dev.abs() <= 0.15)).all() and (down == (dev < -0.15)).all()
    idx = panel4["AAAUSDT"].index
    laid = pd.Series(fresh.daily_on_bars(idx, btc), index=idx)
    day = pd.Timestamp("2022-03-31", tz="UTC")
    for hour in (0, 4, 8, 12, 16):                              # the day is not over: only yesterday is known
        assert laid[day + pd.Timedelta(hours=hour)] == btc[day - pd.Timedelta(days=1)]
    assert laid[day + pd.Timedelta(hours=20)] == btc[day]       # the 20:00 bar closes together with its day
    used = pd.DatetimeIndex((idx + pd.Timedelta(hours=4)).normalize() - pd.Timedelta(days=1))
    assert ((used + pd.Timedelta(days=1)) <= idx + pd.Timedelta(hours=4)).all()     # never a day still open
    assert np.isnan(fresh.daily_on_bars(idx[:1], btc.iloc[5:]))[0]      # no completed day on file: nothing assumed
    p = {"n": 30, "k10": 15, "target": 0, "band_pct": 15, "stop_mult": 4}
    ent, ex = fresh.range_4h_signals(p, panel4, btc)
    ent1, ex1 = fresh.range_4h_signals({**p, "target": 1}, panel4, btc)
    total = 0
    for s in panel4:
        c, i = panel4[s]["Close"], panel4[s].index
        mid, sd = c.rolling(30).mean(), c.rolling(30).std()
        f, d = fresh.daily_on_bars(i, flat) == 1.0, fresh.daily_on_bars(i, down) == 1.0
        assert ent[s].index.equals(i) and ex[s].index.equals(i) and ent[s].dtype == bool and ex[s].dtype == bool
        assert (ent[s].to_numpy() == ((c < mid - 1.5 * sd).to_numpy() & f)).all()
        assert (ex[s].to_numpy() == ((c >= mid).to_numpy() | d)).all()
        assert (ex1[s].to_numpy() == ((c >= mid + 1.5 * sd).to_numpy() | d)).all() and ent1[s].equals(ent[s])
        assert not ent[s].to_numpy()[~f].any() and ex[s].to_numpy()[d].all()
        total += int(ent[s].sum())
    assert total > 100
    cut = pd.Timestamp("2022-03-31 12:00", tz="UTC")            # everything known when that bar closed, no more
    short4 = {s: df.loc[:cut] for s, df in panel4.items()}
    ent2, ex2 = fresh.range_4h_signals(p, short4, btc.loc[:pd.Timestamp("2022-03-30", tz="UTC")])
    for s in panel4:
        assert ent[s].loc[:cut].equals(ent2[s]) and ex[s].loc[:cut].equals(ex2[s])
    assert sum(s["family"] == "range_4h" for s in fresh.generate("any", 0)) == 8
    assert fresh.FAMILY_INTERVAL == {"range_4h": "4h"} and "range_4h" in fresh.GRID_ONLY
    specs = fresh.generate("any", 60)                           # the base grid only: never drawn at random ...
    assert sum(s["family"] == "range_4h" for s in specs) == 8 and len(specs) == len(fresh.generate("any", 0)) + 60
    fresh.FAMILIES = {k: v for k, v in fresh.FAMILIES.items() if k != "range_4h"}
    assert fresh.generate("any", 60) == [s for s in specs if s["family"] != "range_4h"]    # ... and the draws are
    fresh.FAMILIES = {"range_4h": RANGE_SMALL}                                             # what they were before
    assert len(fresh.generate("any", 5)) == 2                   # nothing to draw from: the grid and no more


def test_a_four_hour_trial_is_pinned_scored_on_daily_returns_and_verified(tmp_path, monkeypatch, cycle):
    assert not os.path.exists(os.path.join(cycle["state"], "panel_4h.json"))    # daily-only folders never read 4h
    monkeypatch.setattr(AE, "FAMILIES", {"breakout": SMALL["breakout"], "range_4h": RANGE_SMALL})
    data, state = make_data_4h(str(tmp_path / "d")), str(tmp_path / "state")
    doc = explorer(state, data).run_cycle("four-1", random_trials=0)
    assert doc["status"] == "CYCLE_COMPLETE" and doc["trials_total"] == 5
    pin = json.load(open(os.path.join(state, "panel_4h.json"), encoding="utf-8"))
    daily_pin = json.load(open(os.path.join(state, "panel.json"), encoding="utf-8"))
    assert pin["interval"] == "4h" and pin["fingerprint"] != daily_pin["fingerprint"]
    assert all(v <= "2024-12-31T20:00:00Z" for v in pin["last"].values())
    trials = explorer(state, data).trials()
    four = {t: x for t, x in trials.items() if x["spec"]["family"] == "range_4h"}
    day = {t: x for t, x in trials.items() if x["spec"]["family"] == "breakout"}
    assert len(four) == 2 and len(day) == 3
    for x in four.values():
        assert x["interval"] == "4h" and x["panel_4h_fingerprint"] == pin["fingerprint"]
        assert x["panel_fingerprint"] == daily_pin["fingerprint"] and x["main"]["trades"] > 20
    for x in day.values():
        assert "interval" not in x and "panel_4h_fingerprint" not in x
    lengths = {(len(x["returns"]["dev"]), len(x["returns"]["val"])) for x in trials.values()}
    assert lengths == {(1461, 731)}                             # one population: the same days for every trial
    assert {r["trial_id"] for r in doc["table"] if r["dsr"] is not None} >= set(four)
    v = explorer(state, data).verify()
    assert v["ok"] and v["recomputed"] == 5 and v["four_hour_trials"] == 2
    assert v["also_recomputed_with_the_frozen_book"] == 1       # the sampled daily trial; 4-hour trials have no
    r = AE.Explorer(state, data, main=MAIN, holdout=HOLD, device="cpu", engine="reference").verify()   # frozen book
    assert r["ok"] and r["recomputed"] == 5
    # a changed 4-hour file is refused by verify and by the next cycle, and nothing new is registered
    path = os.path.join(data, "AAAUSDT_4h.csv")
    lines = open(path, encoding="utf-8").read().split("\n")
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines[:3000] + lines[3001:]))
    bad = explorer(state, data).verify()
    assert not bad["ok"] and "panel_4h.json" in bad["problems"][0]
    before = open(os.path.join(state, "register.jsonl"), "rb").read()
    monkeypatch.setattr(AE, "FAMILIES", {"range_4h": (RANGE_SMALL[0], [(40, 20, 0, 100, 4)], RANGE_SMALL[2])})
    with pytest.raises(AE.ExploreError, match="panel_4h.json"):
        explorer(state, data).run_cycle("four-2", random_trials=0)
    assert open(os.path.join(state, "register.jsonl"), "rb").read() == before
    # no 4-hour history at all: refused before anything is registered
    only_daily = make_data(str(tmp_path / "daily_only"))
    with pytest.raises(AE.ExploreError, match="no 4h history"):
        explorer(str(tmp_path / "state2"), only_daily).run_cycle("four-1", random_trials=0)
    assert not os.path.exists(os.path.join(str(tmp_path / "state2"), "register.jsonl"))


# ---------------------------------------------------------------------------------------------- added exits
def _exit_book(fresh, bars, trail_atr=0.0, target_r=0.0, atr=None):
    """One coin bought at the open of bar 1 (signal at bar 0), hand-made daily bars (open, high, low, close)."""
    idx = pd.date_range("2022-01-01", periods=len(bars), freq="D", tz="UTC")
    frame = pd.DataFrame(bars, columns=["Open", "High", "Low", "Close"], index=idx, dtype=float)
    frame["Volume"] = 1e9
    limits = fresh.RiskLimits(risk_per_trade=0.005, max_position_pct=0.10, max_exposure_pct=0.30,
                              max_open_positions=3, max_daily_loss_pct=1.0, max_drawdown_pct=1.0,
                              min_notional=1.0, max_cost_to_risk=1.0, kill_switch_file="")
    ent = pd.Series(False, index=idx)
    ent.iloc[0] = True
    a = pd.Series(2.0 if atr is None else atr, index=idx, dtype=float)
    prep = fresh.PreparedBook({"AAAUSDT": frame}, "2022-01-01", "2022-02-01")
    res = fresh.simulate_fast(prep, {"AAAUSDT": ent}, {"AAAUSDT": pd.Series(False, index=idx)}, {"AAAUSDT": a},
                              limits, fresh.PF.Costs(0.0, 0.001, 0.01), capital=10000.0, trail_atr=trail_atr,
                              target_r=target_r)
    assert len(res.trades) == 1
    return res.trades.iloc[0], idx


EXIT_BARS = [(100, 100, 100, 100), (100, 101.5, 99.5, 101), (101, 106, 100, 105), (105, 105, 102, 103),
             (103, 104, 100.5, 102), (102, 102, 102, 102), (102, 102, 102, 102)]


def test_a_trailing_stop_only_rises_is_known_the_bar_before_and_fills_like_a_stop():
    fresh = _load("auto_explore_fresh_copy_trail", "research/auto_explore.py")
    fill = 100 * 1.001                                          # bought at the open of bar 1 with slippage
    plain, idx = _exit_book(fresh, EXIT_BARS)
    assert plain["reason"] == "end_of_period" and plain["stop"] == fill - 3 * 2.0      # the opening stop: 3 ATRs
    # 2 ATRs under the highest close: 97 after bar 1, 101 after bar 2. Bar 2's own low of 100 is under 101 and
    # the trade survives it: a level only exists once the close that sets it is known.
    t, _ = _exit_book(fresh, EXIT_BARS, trail_atr=2.0)
    assert t["reason"] == "trailing_stop" and t["exit_day"] == idx[4] and t["exit_raw"] == 101.0
    assert t["exit"] == 101.0 * (1 - 0.01)                      # the stop's slippage, not the ordinary one
    assert t["stop"] == plain["stop"] and t["initial_risk"] == plain["initial_risk"]   # R keeps its meaning
    assert t["qty"] == plain["qty"] and t["entry"] == plain["entry"]                   # sizing is untouched
    # a wider ATR at bar 3 would put the level at 97: it never moves down, so the exit is the same
    wide, _ = _exit_book(fresh, EXIT_BARS, trail_atr=2.0, atr=[2, 2, 2, 4, 4, 4, 4])
    assert wide["exit_day"] == idx[4] and wide["exit_raw"] == 101.0
    # a bar that opens under the level is sold at its open
    gap = EXIT_BARS[:4] + [(99, 100, 98, 99)] + EXIT_BARS[5:]
    g, _ = _exit_book(fresh, gap, trail_atr=2.0)
    assert g["reason"] == "trailing_stop" and g["exit_raw"] == 99.0 and g["exit"] == 99.0 * (1 - 0.01)
    # before the price has risen, the level is still the opening stop and is still called a stop-loss
    fall = [EXIT_BARS[0], (100, 100.5, 99, 99.5), (99.5, 99.5, 93, 94)] + EXIT_BARS[5:]
    f, _ = _exit_book(fresh, fall, trail_atr=4.0)
    assert f["reason"] == "stop_loss" and f["exit_raw"] == plain["stop"]
    # a trail too wide to ever pass the opening stop changes nothing at all
    far, _ = _exit_book(fresh, EXIT_BARS, trail_atr=1000.0)
    assert far.equals(plain)


def test_a_profit_target_is_a_resting_sell_and_the_stop_wins_a_bar_that_reaches_both():
    fresh = _load("auto_explore_fresh_copy_target", "research/auto_explore.py")
    fill = 100 * 1.001
    target = fill + 1.0 * (3 * 2.0)                             # one opening stop distance above the entry: 106.1
    plain, idx = _exit_book(fresh, EXIT_BARS)
    miss, _ = _exit_book(fresh, EXIT_BARS, target_r=1.0)        # bar 2's high of 106 is under it
    assert miss.equals(plain)
    hit = EXIT_BARS[:2] + [(101, 107, 100, 105)] + EXIT_BARS[3:]
    t, _ = _exit_book(fresh, hit, target_r=1.0)
    assert t["reason"] == "take_profit" and t["exit_day"] == idx[2] and t["exit_raw"] == target
    assert t["exit"] == target * (1 - 0.001) and t["r"] > 0     # ordinary slippage; R against the opening risk
    assert t["stop"] == plain["stop"] and t["qty"] == plain["qty"]
    gap = EXIT_BARS[:2] + [(108, 109, 107, 108)] + EXIT_BARS[3:]
    g, _ = _exit_book(fresh, gap, target_r=1.0)                 # opens above the target: sold at the open
    assert g["reason"] == "take_profit" and g["exit_raw"] == 108.0
    both = EXIT_BARS[:2] + [(101, 107, 93, 105)] + EXIT_BARS[3:]
    b, _ = _exit_book(fresh, both, target_r=1.0)                # stop and target in one bar: the stop is taken
    assert b["reason"] == "stop_loss" and b["exit_raw"] == plain["stop"] and b["r"] < 0
    first = [EXIT_BARS[0], (100, 107, 99.5, 101)] + EXIT_BARS[2:]
    e, _ = _exit_book(fresh, first, target_r=1.0)               # reached in the bar the trade was opened
    assert e["reason"] == "take_profit" and e["exit_day"] == idx[1]


RS_EXITS_SMALL = (("lookback", "top_k", "btc", "trail10", "target10"), [(28, 2, 0, 10, 0), (28, 2, 0, 0, 10)],
                  {"lookback": (7, 60), "top_k": (1, 4), "btc": (0, 1), "trail10": (0, 80), "target10": (0, 80)})


def test_exit_rule_trials_are_their_parent_rule_plus_one_exit(tmp_path):
    fresh = _load("auto_explore_fresh_copy_exits", "research/auto_explore.py")
    assert fresh.EXIT_FAMILIES == {"rs_exits": "relstrength", "regime_exits": "regime_switch"}
    assert set(fresh.EXIT_FAMILIES) <= set(fresh.GRID_ONLY)     # a fixed grid: never drawn at random
    grid = fresh.generate("any", 0)
    assert sum(s["family"] == "rs_exits" for s in grid) == 8 and sum(s["family"] == "regime_exits" for s in grid) == 4
    drawn = fresh.generate("any", 80)
    assert sum(s["family"] in fresh.EXIT_FAMILIES for s in drawn) == 12
    assert fresh.make_spec("rs_exits", (14, 3, 1, 0, 0)) is None                # no added exit: the parent itself
    assert fresh.make_spec("regime_exits", (14, 3, 5, 10, 10, 0, 0)) is None
    for s in grid:                                              # each is the parent's setting with one exit added
        if s["family"] in fresh.EXIT_FAMILIES:
            parent = fresh.FAMILIES[fresh.EXIT_FAMILIES[s["family"]]][0]
            assert set(s["params"]) == set(parent) | {"trail10", "target10"}
            assert (s["params"]["trail10"] > 0) != (s["params"]["target10"] > 0)
    panel, _ = fresh.load_panel(make_data(str(tmp_path / "d")), MAIN + HOLD)
    ev = fresh.Evaluator(panel, MAIN, HOLD, "cpu")
    ref = fresh.Evaluator(panel, MAIN, HOLD, "cpu", engine="reference")

    def go(e, spec):                                            # every evaluation needs a registered trial
        return e.run(spec, xr_permits(tmp_path / "xr", [spec])[spec["spec_hash"]])
    for child, parent, far in (("rs_exits", ("relstrength", (28, 2, 0)), (28, 2, 0)),
                               ("regime_exits", ("regime_switch", (28, 2, 5, 30, 10)), (28, 2, 5, 30, 10))):
        base = go(ev, fresh.make_spec(*parent))
        assert base["main"]["trades"] > 30 and "exit_reasons" not in base["main"]
        for extra in ((100000, 0), (0, 100000)):                # an exit that can never be reached: the parent,
            same = go(ev, fresh.make_spec(child, far + extra))  # and through the frozen book as well
            reasons = same["main"].pop("exit_reasons")
            assert fresh.canonical(same) == fresh.canonical(base)
            assert fresh.canonical(base) == fresh.canonical(go(ref, fresh.make_spec(*parent)))
            assert set(reasons) <= {"stop_loss", "signal_exit", "end_of_period"}
            assert sum(reasons.values()) == base["main"]["trades"]
        trail = go(ev, fresh.make_spec(child, far + (10, 0)))
        take = go(ev, fresh.make_spec(child, far + (0, 10)))
        assert trail["main"]["exit_reasons"]["trailing_stop"] > 5 and "take_profit" not in trail["main"]["exit_reasons"]
        assert take["main"]["exit_reasons"]["take_profit"] > 5 and "trailing_stop" not in take["main"]["exit_reasons"]
        assert trail["returns"] != base["returns"] and take["returns"] != base["returns"]
        again = go(ref, fresh.make_spec(child, far + (10, 0)))  # the frozen book has no such exit: the fast engine
        assert fresh.canonical(again) == fresh.canonical(trail)  # runs these whatever engine was asked for


def test_exit_rule_trials_are_registered_counted_and_verified(tmp_path, monkeypatch, cycle):
    monkeypatch.setattr(AE, "FAMILIES", {"breakout": SMALL["breakout"], "rs_exits": RS_EXITS_SMALL})
    data, state = make_data(str(tmp_path / "d")), str(tmp_path / "state")
    doc = explorer(state, data).run_cycle("exits-1", random_trials=0)
    assert doc["status"] == "CYCLE_COMPLETE" and doc["trials_total"] == 5
    trials = explorer(state, data).trials()
    own = {t: x for t, x in trials.items() if x["spec"]["family"] == "rs_exits"}
    assert len(own) == 2 and all(sum(x["main"]["exit_reasons"].values()) == x["main"]["trades"] for x in own.values())
    assert all("exit_reasons" not in x["main"] for t, x in trials.items() if t not in own)
    assert {r["trial_id"] for r in doc["table"] if r["dsr"] is not None} >= set(own)   # in the same correction
    assert not os.path.exists(os.path.join(state, "panel_4h.json"))
    v = explorer(state, data).verify()
    assert v["ok"] and v["recomputed"] == 5 and v["exit_rule_trials"] == 2 and v["four_hour_trials"] == 0
    assert v["also_recomputed_with_the_frozen_book"] == 1       # the sampled breakout trial only
    r = AE.Explorer(state, data, main=MAIN, holdout=HOLD, device="cpu", engine="reference").verify()
    assert r["ok"] and r["recomputed"] == 5
    path = [p for p in (os.path.join(state, "trials", f"{t}.json") for t in own)][0]
    stored = json.load(open(path, encoding="utf-8"))
    stored["main"]["exit_reasons"]["take_profit"] = 999          # a changed stored result is caught
    json.dump(stored, open(path, "w", encoding="utf-8"))
    assert not explorer(state, data).verify()["ok"]


# ---------------------------------------------------------------------------------------------- I1: permits
def test_evaluation_without_a_permit_for_a_registered_trial_is_refused(tmp_path, cycle):
    state, data = copy_of(cycle, tmp_path)
    ex = explorer(state, data)
    panel, _ = AE.load_panel(data, MAIN + HOLD)
    ev = AE.Evaluator(panel, MAIN, HOLD, "cpu")
    unregistered = AE.make_spec("breakout", (37, 11, 0))
    for bad in (None, object(), "EXP-000001", {"trial_id": "EXP-000001"}):
        with pytest.raises(AE.ExploreError, match="unregistered evaluation refused"):
            ev.run(unregistered, bad)
        with pytest.raises(AE.ExploreError, match="unregistered evaluation refused"):
            ev.stress(unregistered, bad)
    trials = ex.trials()
    tid = sorted(trials)[0]
    spec = trials[tid]["spec"]
    permit = ex.permit(tid)
    assert AE.canonical(ev.run(spec, permit)["main"]) == AE.canonical(trials[tid]["main"])   # results unchanged
    with pytest.raises(AE.ExploreError, match="not registered with this spec"):
        ev.run(unregistered, permit)                            # a valid permit does not cover another spec
    with pytest.raises(AE.ExploreError, match="not a registered trial"):
        ex.permit("EXP-999999")
    with pytest.raises(AE.ExploreError, match="not a registered trial"):
        ev.run(spec, AE.LegacyPermit(permit.register_path, "EXP-999999", permit.line_digest))
    with pytest.raises(AE.ExploreError, match="not registered with this spec"):
        ev.run(spec, AE.LegacyPermit(permit.register_path, tid, "0" * 64))
    reg = os.path.join(state, "register.jsonl")                 # a rewritten register voids every permit
    lines = open(reg, encoding="utf-8").read().split("\n")
    lines[0] = lines[0].replace('"trial_id"', '"trial_id" ', 1)
    open(reg, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    with pytest.raises(AE.ExploreError, match="permit refused"):
        ev.run(spec, permit)
    # unified-registry permits: evaluate only while there is no outcome, recompute only a completed result
    xr = tmp_path / "xr"
    p = xr_permits(xr, [unregistered])[unregistered["spec_hash"]]
    out = ev.run(unregistered, p)
    with pytest.raises(AE.ExploreError, match="another candidate"):
        ev.run(AE.make_spec("breakout", (38, 11, 0)), p)
    XR.Registry(str(xr)).record_outcome(p.exp_id, "completed", {"return_pct": out["main"]["return_pct"]})
    with pytest.raises(AE.ExploreError, match="already has an outcome"):
        ev.run(unregistered, p)
    again = XR.Registry(str(xr)).issue_permit(p.exp_id, "recompute")
    assert AE.canonical(ev.run(unregistered, again)) == AE.canonical(out)


# ---------------------------------------------------------------------------------------------- I1: the nightly cycle
CYCLE_CODE = r"""
import json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import auto_explore as AE
fam = json.loads(sys.argv[2])
AE.FAMILIES = {k: (tuple(v[0]), [tuple(x) for x in v[1]], v[2]) for k, v in fam.items()}
ex = AE.Explorer(sys.argv[3], sys.argv[4], main=json.loads(sys.argv[5]), holdout=json.loads(sys.argv[6]), device="cpu")
doc = ex.run_cycle(sys.argv[7], random_trials=int(sys.argv[8]))
print(json.dumps({"trials_total": doc["trials_total"]}))
"""


def _cycle_process(state, data, key, random_trials):
    return subprocess.Popen([sys.executable, "-B", "-c", CYCLE_CODE, os.path.join(ROOT, "research"), json.dumps(SMALL),
                             state, data, json.dumps(MAIN), json.dumps(HOLD), key, str(random_trials)],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _sync(root, sources_file):
    return subprocess.run([sys.executable, "-B", os.path.join(ROOT, "research", "experiment_registry.py"), "--root",
                           root, "sync-legacy", "--sources-file", sources_file], cwd=ROOT, capture_output=True,
                          text=True, timeout=300)


def test_the_nightly_cycle_keeps_working_beside_the_unified_registry(tmp_path, monkeypatch, small_families):
    data, state, root = make_data(str(tmp_path / "data")), str(tmp_path / "state"), str(tmp_path / "registry")
    sources = [{"name": "nightly", "kind": "auto_explore_register", "path": os.path.join(state, "register.jsonl"),
                "universe": "fixture"}]
    sources_file = str(tmp_path / "sources.json")
    json.dump(sources, open(sources_file, "w", encoding="utf-8"))
    reg = XR.Registry(root)
    reg.init()
    # 1. a cycle runs in its own process (as the scheduled task's child does) while syncs run in other processes
    proc = _cycle_process(state, data, "night-1", 3)
    syncs = []
    while proc.poll() is None:
        if os.path.exists(os.path.join(state, "register.jsonl")):
            syncs.append(_sync(root, sources_file))
    out, err = proc.communicate()
    assert proc.returncode == 0, err
    assert syncs and all(r.returncode == 0 for r in syncs), [r.stdout for r in syncs if r.returncode]
    total = json.loads(out.strip().splitlines()[-1])["trials_total"]
    # 2. until the last lines are imported, selection is refused; then every trial is there exactly once
    if reg.unsynced(reg.view(), sources):
        with pytest.raises(XR.SelectionRefused, match="not fully synchronised"):
            reg.selection_population(sources)
    assert _sync(root, sources_file).returncode == 0
    sel = reg.selection_population(sources)
    assert len(sel["eligible"]) == total and reg.population()["registered_experiments"] == total
    assert reg.verify()["ok"]
    before = open(os.path.join(state, "register.jsonl"), "rb").read()
    assert _sync(root, sources_file).returncode == 0            # a repeat imports nothing and changes nothing
    assert reg.population()["registered_experiments"] == total
    assert open(os.path.join(state, "register.jsonl"), "rb").read() == before
    # 3. the explorer still verifies every trial with its own permits
    v = explorer(state, data).verify()
    assert v["ok"] and v["recomputed"] == total
    # 4. an interrupted cycle: registered trials without results stay pending, and selection waits for them
    calls = {"n": 0}
    real_run = AE.Evaluator.run

    def crash_after_one(self, spec, permit=None):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("simulated crash")
        return real_run(self, spec, permit)
    monkeypatch.setattr(AE.Evaluator, "run", crash_after_one)
    with pytest.raises(RuntimeError, match="simulated crash"):
        explorer(state, data).run_cycle("night-2", random_trials=3)
    monkeypatch.setattr(AE.Evaluator, "run", real_run)
    assert reg.unsynced(reg.view(), sources)
    with pytest.raises(XR.SelectionRefused, match="not fully synchronised"):
        reg.selection_population(sources)
    assert _sync(root, sources_file).returncode == 0
    with pytest.raises(XR.SelectionRefused, match="no outcome yet"):
        reg.selection_population(sources)
    explorer(state, data).run_cycle("night-2", random_trials=3)      # the next run resumes the unfinished trials
    assert _sync(root, sources_file).returncode == 0
    sel = reg.selection_population(sources)
    assert len(sel["eligible"]) == len(explorer(state, data).trials())
    assert reg.verify()["ok"] and explorer(state, data).verify()["ok"]
    # 5. the scheduled wrapper is untouched by I1: it still only starts auto_explore's own commands
    task_src = open(os.path.join(ROOT, "research", "auto_explore_task.py"), encoding="utf-8").read()
    assert "experiment_registry" not in task_src and "run-cycle" in task_src and "verify" in task_src
