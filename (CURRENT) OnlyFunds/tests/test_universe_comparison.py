"""Offline synthetic universe-comparison harness (liquidity-screened 5-10 pairs versus up to 50).

Synthetic multi-pair data (RL1), point-in-time screen and no look-ahead, identical rules across arms, costs, caps,
drawdown, clustered exposure, the paired comparison and DSR population (RL2), the power-derived minimum holdout,
pre-registration, RL0 job recovery, fail-closed behaviour, labels and isolation. Temporary folders only; every child
process loads the network guard through a ``sitecustomize`` on PYTHONPATH."""
import ast
import copy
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

from core import universe_comparison as U
from core.research_engine import datasets as D
from core.research_engine import datasource as DS
from core.research_engine import jobs as J
from core.research_engine import orchestrator as O
from core.stats import bootstrap as SB
from core.stats import dsr as SD
from core.stats import multiple as SM
from core.stats import power as SP

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DAY = DS.INTERVAL_MS["1d"]
W = U.CONFIG["window"]["warmup_bars"]
SITE = textwrap.dedent("""
    try:
        import of2_net_guard  # records and blocks external network, as in the parent test run
    except ImportError:
        import socket
        def _blocked(*a, **k):
            raise OSError("network blocked in comparison test process")
        socket.socket.connect = _blocked
        socket.getaddrinfo = _blocked
""")


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(SITE)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(site)] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    return tmp_path


def py(code, timeout=600):
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=APP, capture_output=True, text=True,
                          timeout=timeout, env=dict(os.environ))


def cli(*args, timeout=600):
    p = subprocess.run([sys.executable, "-m", "core.universe_comparison", *args], cwd=APP, capture_output=True,
                       text=True, timeout=timeout, env=dict(os.environ))
    try:
        out = json.loads(p.stdout)
    except ValueError:
        out = None
    return p.returncode, out, p


def _tree(path, skip=()):
    out = {}
    for d, _, files in os.walk(str(path)):
        for fn in files:
            rel = os.path.relpath(os.path.join(d, fn), str(path))
            if fn.endswith(".lock") or rel.split(os.sep)[0] in skip:
                continue
            out[rel] = hashlib.sha256(open(os.path.join(d, fn), "rb").read()).hexdigest()
    return out


def mem_panel(seed=7, world="planted", total=W + 300):
    """The same synthetic panel, built in memory from the RL1-compatible sources (no store)."""
    members = U.panel_members(seed)
    syms, clusters, cols = [], [], []
    for m in members:
        last = total if m["delist_index"] is None else min(total, m["delist_index"])
        if last - m["list_index"] <= 0:
            continue
        rows = U.PanelMemberSource(m, seed, world).bars(0, last - m["list_index"])
        syms.append(m["symbol"])
        clusters.append(m["cluster"])
        cols.append((m["list_index"], rows))
    close = np.full((total, len(syms)), np.nan)
    qvol = np.full((total, len(syms)), np.nan)
    for j, (lo, rows) in enumerate(cols):
        c = np.array([r["close"] for r in rows])
        close[lo:lo + len(rows), j] = c
        qvol[lo:lo + len(rows), j] = c * np.array([r["volume"] for r in rows])
    order = np.argsort(syms)
    return U.Panel([syms[i] for i in order], [clusters[i] for i in order], close[:, order], qvol[:, order],
                   DS.SYNTHETIC_EPOCH_MS, DAY)


def crafted(specs, n=200, seed=1):
    """specs: symbol -> (first index, last index exclusive, quote volume, cluster)."""
    rng = np.random.default_rng(seed)
    syms = sorted(specs)
    close = np.full((n, len(syms)), np.nan)
    qvol = np.full((n, len(syms)), np.nan)
    for j, s in enumerate(syms):
        a, b, q, _ = specs[s]
        close[a:b, j] = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, b - a)))
        qvol[a:b, j] = q
    return U.Panel(syms, [specs[s][3] for s in syms], close, qvol, DS.SYNTHETIC_EPOCH_MS, DAY)


def with_future_changed(panel, t):
    close, qvol = panel.close.copy(), panel.qvol.copy()
    close[t:] *= np.exp(np.random.default_rng(3).normal(0, 0.2, close[t:].shape))
    qvol[t:] *= 50.0
    return U.Panel(panel.symbols, panel.clusters, close, qvol, panel.start_ms, panel.step_ms)


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    root = tmp_path_factory.mktemp("cmp") / "re"
    out = U.run(str(root), "planted", 7)
    assert out["exit_code"] == 0, out
    st = U.ComparisonRegister(str(root)).state()
    return {"root": str(root), "out": out, "state": st, "plan": st["plans"][out["plan_id"]]["plan"],
            "evaluation": json.load(open(out["evaluation_path"], encoding="utf-8"))}


def outcomes(f):
    ids = f["out"]["trial_ids"]
    return {a: U.read_outcome(U._outcome_path(f["root"], f["out"]["plan_id"], ids[a]), ids[a]) for a in U.ARMS}


# ============================================================================ synthetic panel (RL1)
def test_panel_bars_are_deterministic_and_do_not_depend_on_how_ranges_are_split():
    m = U.panel_members(7)[3]
    a, b = U.PanelMemberSource(m, 7, "planted"), U.PanelMemberSource(m, 7, "planted")
    assert a.bars(0, 300) == b.bars(0, 100) + b.bars(100, 200)
    assert a.fingerprint == b.fingerprint and a.fingerprint != U.PanelMemberSource(m, 7, "noise").fingerprint
    assert U.panel_members(7) == U.panel_members(7) and U.panel_members(7) != U.panel_members(8)
    assert all(DS.SYMBOL_RE.match(x["symbol"]) for x in U.panel_members(7))


def test_pairs_are_correlated_through_market_and_cluster_shocks():
    p = mem_panel(world="noise", total=600)
    full = [j for j in range(len(p.symbols)) if np.isfinite(p.ret[1:, j]).all()]
    c = np.corrcoef(p.ret[1:, full].T)
    same = [c[i, k] for i in range(len(full)) for k in range(i) if p.clusters[full[i]] == p.clusters[full[k]]]
    other = [c[i, k] for i in range(len(full)) for k in range(i) if p.clusters[full[i]] != p.clusters[full[k]]]
    assert np.mean(same) > np.mean(other) > 0.1


def test_worlds_share_the_universe_and_volumes_and_differ_only_in_the_planted_term():
    a, b = mem_panel(world="noise"), mem_panel(world="planted")
    assert a.symbols == b.symbols and np.allclose(np.nan_to_num(a.qvol), np.nan_to_num(b.qvol), rtol=1e-6)
    assert not np.allclose(np.nan_to_num(a.close), np.nan_to_num(b.close))


def test_a_delisted_pair_has_no_later_bars():
    m = next(x for x in U.panel_members(7) if x["delist_index"] is not None)
    src = U.PanelMemberSource(m, 7, "noise")
    assert len(src.bars(0, src.available)) == src.available
    with pytest.raises(DS.SourceError):
        src.bars(0, src.available + 1)


def test_rl1_stores_pairs_only_as_synthetic_and_refuses_evidence_purposes(planted):
    store = D.DatasetStore(planted["root"])
    pin = next(iter(planted["plan"]["datasets"].values()))
    decl = store.verify(pin["dataset_id"])["_declaration"]
    assert decl["role"] == D.SYNTHETIC and decl["synthetic"] and decl["source"]["generator"] == U.PANEL_GENERATOR
    for purpose in (D.CONFIRMATORY_EVIDENCE, D.PROFITABILITY_CLAIM):
        with pytest.raises(D.PurposeRefused):
            store.load(pin["dataset_id"], purpose)
    assert store.fingerprint(pin["dataset_id"]) == pin["fingerprint"]


# ============================================================================ point-in-time screen
def test_the_screen_uses_only_bars_before_the_window():
    p = mem_panel()
    assert U.screen(p.upto(W)) == U.screen(with_future_changed(p, W).upto(W))
    assert U.screen(p.upto(W)) != U.screen(with_future_changed(p, W - 30).upto(W))  # earlier bars do matter


def test_eligibility_is_point_in_time_and_excludes_unseen_young_delisted_and_illiquid_pairs():
    t = 150
    specs = {"SYNA": (0, 200, 9e6, 0), "SYNB": (0, 200, 9e6, 1), "SYNC": (0, 200, 4e7, 0),
             "SYNLATE": (160, 200, 9e9, 2), "SYNYOUNG": (100, 200, 9e9, 2), "SYNGONE": (0, 140, 9e9, 3),
             "SYNTHIN": (0, 200, 1e5, 3)}
    scr = U.screen(crafted(specs).upto(t))
    assert [r["symbol"] for r in scr["ranking"]] == ["SYNC", "SYNA", "SYNB"]  # by volume, ties by symbol
    ex = scr["excluded"]
    assert ex["SYNLATE"].startswith("not listed") and "bars before the window" in ex["SYNYOUNG"]
    assert "delisted" in ex["SYNGONE"] and ex["SYNTHIN"].startswith("trailing median")


def test_both_arms_come_from_one_ranking_and_sizes_are_enforced():
    scr = {"ranking": [{"symbol": f"SYN{i:03d}"} for i in range(60)]}
    arms = U.choose_arms(scr, 8, 50)
    assert arms["narrow"]["symbols"] == arms["broad"]["symbols"][:8] and arms["broad"]["size"] == 50
    assert U.choose_arms({"ranking": scr["ranking"][:30]}, 5, 50)["broad"]["size"] == 30  # "up to 50"
    for n, b in ((4, 50), (11, 50), (8, 51), (8, 8), (True, 50)):
        with pytest.raises(U.PlanInvalid):
            U.choose_arms(scr, n, b)
    with pytest.raises(U.PlanInvalid):
        U.choose_arms({"ranking": scr["ranking"][:8]}, 8, 50)


# ============================================================================ power-derived minimum holdout
def test_the_planned_minimum_holdout_comes_from_rl2_power():
    pw = U.planned_min_holdout(U.POWER_SYNTHETIC)
    assert pw["min_holdout_bars"] == SP.min_sample_size(0.002, 0.01, 0.05 / 3, 0.8, True) == 265
    inflated = U.planned_min_holdout(dict(U.POWER_SYNTHETIC, variance_inflation=2.0))["min_holdout_bars"]
    assert inflated == SP.min_sample_size(0.002, 0.01 * 2 ** 0.5, 0.05 / 3, 0.8, True) > 265
    for bad in ({}, dict(U.POWER_SYNTHETIC, family_size=0), dict(U.POWER_SYNTHETIC, variance_inflation=0.5),
                dict(U.POWER_SYNTHETIC, effect_per_bar=0.0), dict(U.POWER_SYNTHETIC, two_sided="yes"),
                dict(U.POWER_SYNTHETIC, extra=1)):
        with pytest.raises(U.PlanInvalid):
            U.planned_min_holdout(bad)


def test_an_underpowered_plan_is_refused_before_anything_is_written(tmp_path):
    root = tmp_path / "re"
    out = U.run(str(root), "planted", 7, holdout=264)
    assert out["exit_code"] == O.EXIT_REFUSED and out["status"] == "REFUSED_UNDERPOWERED" and "265" in out["reason"]
    assert not root.exists()


def test_plan_holdout_cli_reports_the_same_number_and_writes_nothing(guarded):
    watched = (os.path.join(APP, "state"), str(guarded))
    before = [_tree(w) for w in watched]
    code, out, p = cli("plan-holdout", "--effect", "0.0005", "--sd", "0.01", "--family-size", "3")
    assert code == 0, p.stderr
    assert out["min_holdout_bars"] == SP.min_sample_size(0.0005, 0.01, 0.05 / 3, 0.8, True)
    assert out["status"] == "PLANNED" and [_tree(w) for w in watched] == before


# ============================================================================ simulation: look-ahead, rules, caps, costs
def _arm(p, k=20):
    return [r["symbol"] for r in U.screen(p.upto(W))["ranking"][:k]]


def test_decisions_never_use_later_bars():
    p = mem_panel()
    syms = _arm(p)
    cut = W + 120
    a = U.simulate_arm(p, syms, W, W + 250, record_weights=True)
    b = U.simulate_arm(with_future_changed(p, cut), syms, W, W + 250, record_weights=True)
    k = cut - W
    assert np.array_equal(a["weights"][:k + 1], b["weights"][:k + 1])  # bar `cut` is decided from bars before it
    assert np.array_equal(a["net"][:k], b["net"][:k])
    assert not np.array_equal(a["weights"], b["weights"])
    d = U.decide(p.upto(cut), np.arange(len(p.symbols)), np.ones(len(p.symbols), bool), U.CONFIG)
    assert U.PanelView is type(p.upto(cut)) and p.upto(cut).close.shape[0] == cut and d["weights"].shape == (len(p.symbols),)
    with pytest.raises(ValueError):
        p.upto(p.n + 1)
    assert not p.upto(cut).close.flags.writeable


def test_signals_risk_rules_window_and_costs_are_identical_across_arms(planted):
    o = outcomes(planted)
    assert o["narrow"]["config_sha256"] == o["broad"]["config_sha256"] == U.sha_obj(planted["plan"]["config"])
    assert o["narrow"]["series"]["open_ms"] == o["broad"]["series"]["open_ms"]
    plan = planted["plan"]
    assert set(plan["arms"]) == {"narrow", "broad"} and set(plan["arms"]["narrow"]) == {"size", "symbols"}
    p = U.load_panel(planted["root"], plan)
    for arm in U.ARMS:  # each arm is exactly the shared simulation applied to its own universe
        sim = U.simulate_arm(p, plan["arms"][arm]["symbols"], plan["window"]["start_index"],
                             plan["window"]["end_index"], plan["config"])
        assert sim["net"].tolist() == o[arm]["series"]["net"]


def test_exposure_cluster_beta_and_position_caps_hold_on_every_bar(planted):
    risk = U.CONFIG["risk"]
    for arm, o in outcomes(planted).items():
        s = o["series"]
        assert max(s["exposure"]) <= risk["gross_cap"] + 1e-9
        assert max(s["max_cluster"]) <= risk["cluster_cap"] + 1e-9
        assert max(s["agg_beta"]) <= risk["beta_cap"] + 1e-9
    p = mem_panel()
    sim = U.simulate_arm(p, _arm(p, 5), W, W + 200, record_weights=True)
    assert sim["weights"].max() <= risk["max_weight_per_pair"] + 1e-12


def test_buys_are_limited_by_volume_participation():
    p = mem_panel()
    syms = _arm(p, 10)
    small = U.simulate_arm(p, syms, W, W + 150)
    big_cfg = copy.deepcopy(U.CONFIG)
    big_cfg["risk"]["starting_capital"] = 5e10
    big = U.simulate_arm(p, syms, W, W + 150, big_cfg)
    assert small["participation_clips"] == 0 < big["participation_clips"]
    assert big["exposure"].mean() < small["exposure"].mean()


def test_net_is_gross_minus_costs_and_doubled_costs_cost_more(planted):
    tiers = U.CONFIG["costs"]["half_spread_tiers"]
    hs = U.half_spread(np.array([1e8, 1e7, 1e6, 1e5]), tiers)
    assert list(hs) == [t[1] for t in tiers] and np.all(np.diff(hs) > 0)  # thinner pairs pay wider spreads
    for arm, o in outcomes(planted).items():
        s, m = o["series"], o["metrics"]
        assert np.allclose(np.array(s["gross"]) - np.array(s["cost"]), s["net"], atol=1e-15)
        assert min(s["cost"]) >= 0 and m["total_cost"] > 0 and abs(m["total_cost"] - sum(s["cost"])) < 1e-12
        assert m["stress_mean_net"] < m["mean_net"]
        assert abs(sum(m["cost_by_tier"].values()) - m["total_cost"]) < 1e-9
    p = mem_panel()
    one = U.simulate_arm(p, _arm(p, 8), W, W + 40)
    two = U.simulate_arm(p, _arm(p, 8), W, W + 40, cost_multiplier=2.0)
    assert two["cost"][0] == pytest.approx(2 * one["cost"][0])
    assert one["exposure"][-1] == 0 or one["cost"][-1] > 0  # the window ends flat and pays the exit


def test_delisted_pairs_are_exited_with_cost_and_never_replaced():
    specs = {f"SYN{c}{i}": (0, 300, 2e7, i % 3) for i in range(6) for c in "AB"}
    specs["SYNA0"] = (0, 230, 9e8, 0)  # the most liquid pair delists inside the window
    p = crafted(specs, n=300, seed=4)
    syms = [r["symbol"] for r in U.screen(p.upto(150))["ranking"][:8]]
    assert syms[0] == "SYNA0"
    sim = U.simulate_arm(p, syms, 150, 300, record_weights=True)
    assert np.all(sim["weights"][230 - 150:, 0] == 0) and sim["members"] == syms
    assert sim["forced_exits"] == int(sim["weights"][229 - 150, 0] > 0)  # held into its last bar -> forced exit
    bh = U.buy_and_hold(p, syms, 150, 300)
    assert bh.size == 150 and np.isfinite(bh).all()


def test_max_drawdown_on_a_known_series():
    assert U.max_drawdown(np.array([0.1, -0.5, 0.2])) == pytest.approx(0.5)
    assert U.max_drawdown(np.array([0.01, 0.02])) == 0.0


def test_effective_positions_use_rl2_participation_ratio():
    specs = {"SYNA": (0, 200, 1e7, 0), "SYNB": (0, 200, 1e7, 1), "SYNC": (0, 200, 1e7, 2)}
    p = crafted(specs)
    close = p.close.copy()
    close[:, 1] = close[:, 0] * 2.0  # B moves exactly with A
    same = U.Panel(p.symbols, p.clusters, close, p.qvol, p.start_ms, p.step_ms)
    two = U._effective_positions(same.upto(150), np.array([True, True, False]), U.CONFIG)
    assert two == pytest.approx(1.0, abs=1e-6)
    three = U._effective_positions(p.upto(150), np.array([True, True, True]), U.CONFIG)
    rr = p.ret[60:150][np.isfinite(p.ret[60:150]).all(1)]
    assert three == pytest.approx(SD.effective_trials_participation_ratio(np.corrcoef(rr.T))) and 2.5 < three <= 3


def _copies_panel(n=400):
    """SYNA and SYNC move exactly with SYNB; SYND, SYNE and SYNF are independent of it and of each other."""
    specs = {s: (0, n, 1e7, i) for i, s in enumerate(["SYNA", "SYNB", "SYNC", "SYND", "SYNE", "SYNF"])}
    p = crafted(specs, n=n)
    close = p.close.copy()
    close[:, 0], close[:, 2] = close[:, 1] * 2.0, close[:, 1] * 3.0
    return U.Panel(p.symbols, p.clusters, close, p.qvol, p.start_ms, p.step_ms)


def test_effective_positions_use_the_held_members_of_a_non_prefix_noncontiguous_arm():
    """Regression (CMP-FIX): the arm-local holdings mask must be mapped onto the panel columns of the arm's members.
    The arm is SYNE, SYNB, SYND: panel columns 4, 1, 3 (not a prefix, not contiguous, not in panel order). Under the
    old mapping, arm positions 0-2 were read as panel columns 0-2 (SYNA, SYNB, SYNC: perfect copies of one pair)."""
    p = _copies_panel()
    arm = ["SYNE", "SYNB", "SYND"]
    cols = np.array([p.symbols.index(s) for s in arm])
    assert cols.tolist() == [4, 1, 3]
    start, end = 100, 400
    sim = U.simulate_arm(p, arm, start, end, U.CONFIG, record_weights=True)
    ex = U.CONFIG["exposure"]
    expected, differs = [], 0
    for i, t in enumerate(range(start, end)):
        if i % ex["checkpoint_every_bars"]:
            continue
        w = sim["weights"][i]
        held = cols[w > 0]  # the panel columns actually held
        if held.size < 2:
            expected.append(float(held.size))
        else:
            rr = p.ret[t - ex["corr_lookback_bars"]:t][:, held]
            expected.append(SD.effective_trials_participation_ratio(np.corrcoef(rr.T)))
            old = U._effective_positions(p.upto(t), w > 0, U.CONFIG)  # the arm-local mask on panel columns
            differs += not old == pytest.approx(expected[-1])
    assert sim["effective_positions"] == pytest.approx(expected, rel=1e-12)
    assert differs > 0  # the old mapping gives a different answer here, so this test fails on the old code


def test_the_effective_positions_diagnostic_does_not_change_pnl_or_costs(monkeypatch):
    p = mem_panel()
    arm = [r["symbol"] for r in U.screen(p.upto(W))["ranking"]][:50]
    base = U.simulate_arm(p, arm, W, p.n, U.CONFIG, record_weights=True)
    monkeypatch.setattr(U, "_effective_positions", lambda view, held, config: None)
    without = U.simulate_arm(p, arm, W, p.n, U.CONFIG, record_weights=True)
    for k in ("net", "gross", "cost", "exposure", "positions", "max_cluster", "agg_beta", "turnover", "tier_cost",
              "weights"):
        assert np.array_equal(base[k], without[k]), k
    assert (base["forced_exits"], base["participation_clips"], base["final_equity"]) == \
        (without["forced_exits"], without["participation_clips"], without["final_equity"])
    assert without["effective_positions"] == [] and len(base["effective_positions"]) > 0


def test_a_fresh_run_agrees_with_the_independent_verifier_and_misalignment_is_still_caught(planted, tmp_path,
                                                                                           monkeypatch):
    from core import comparison_verifier as V
    copy_root = str(tmp_path / "copy")  # verify a copy, so the shared fixture state gets no verification record
    shutil.copytree(planted["root"], copy_root)
    rec = V.verify_plan(copy_root, planted["out"]["plan_id"])
    assert rec["status"].startswith("VERIFIED") and rec["detail"]["failed_checks"] == [], rec["detail"]
    # Re-inject the old arm-local mapping for one fresh run: the verifier must reject that metric and nothing else.
    cols, sim, eff = {}, U.simulate_arm, U._effective_positions

    def tracked(panel, symbols, *a, **k):
        cols["now"] = np.array([panel.symbols.index(s) for s in symbols])
        return sim(panel, symbols, *a, **k)

    def misaligned(view, held, config):
        old = np.zeros(held.size, dtype=bool)
        old[[i for i, c in enumerate(cols["now"]) if held[c]]] = True  # arm positions read as panel columns
        return eff(view, old, config)
    monkeypatch.setattr(U, "simulate_arm", tracked)
    monkeypatch.setattr(U, "_effective_positions", misaligned)
    root = str(tmp_path / "misaligned")
    out = U.run(root, "planted", 7, 8, 50, 300)
    assert out["exit_code"] == 0, out
    bad = V.verify_plan(root, out["plan_id"])
    assert bad["status"] == "REJECTED_MISMATCH" and bad["detail"]["failed_checks"] == ["effective_positions"]


# ============================================================================ paired comparison and RL2 statistics
def test_the_paired_comparison_recomputes_from_outcomes_with_rl2(planted):
    ev, o = planted["evaluation"], outcomes(planted)
    assert ev["status"] == "EVALUATED"
    b = U.CONFIG["test"]["bootstrap"]
    diff = np.array(o["broad"]["series"]["net"]) - np.array(o["narrow"]["series"]["net"])
    up = SB.circular_block_bootstrap_mean(diff, b["block_bars"], b["n_boot"], b["seed"])
    down = SB.circular_block_bootstrap_mean(-diff, b["block_bars"], b["n_boot"], b["seed"])
    p = ev["paired"]
    # numpy's vectorised means may differ in the last bit with memory alignment: compare to 1e-12
    assert [p["mean"], p["ci_low"], p["ci_high"]] == pytest.approx([up.estimate, up.ci_low, up.ci_high], rel=1e-12)
    assert p["p_two_sided"] == min(1.0, 2 * min(up.p_one_sided_le_0, down.p_one_sided_le_0))
    pv = {"broad_vs_narrow": p["p_two_sided"]}
    for arm in U.ARMS:
        s = o[arm]["series"]
        pv[f"{arm}_vs_baseline"] = SB.circular_block_bootstrap_mean(
            np.array(s["net"]) - np.array(s["baseline"]), b["block_bars"], b["n_boot"], b["seed"]).p_one_sided_le_0
    assert ev["holm"]["adjusted"] == pytest.approx(SM.holm_decisions("x", pv, 0.05).adjusted, rel=1e-12)
    pop = SD.TrialPopulation(**U.ComparisonRegister(planted["root"]).population_kwargs(ev["population"]["name"]))
    assert pop.n == ev["population"]["n_trials"] == 2
    for arm in U.ARMS:
        mo = o[arm]["metrics"]["moments"]
        r = SD.deflated_sharpe(pop, ev["trial_ids"][arm], SD.SharpeMoments(mo["n_obs"], mo["sharpe"], mo["skew"],
                                                                           mo["kurtosis"]))
        assert ev["arms_detail"][arm]["dsr"]["dsr"] == pytest.approx(r.dsr, rel=1e-12)
    assert ev["label"] in ("NO_SYNTHETIC_DIFFERENCE", "SYNTHETIC_DIFFERENCE_BROAD_AHEAD",
                           "SYNTHETIC_DIFFERENCE_NARROW_AHEAD")
    assert ev["power"]["min_holdout_bars"] == 265 <= p["n_bars"] == 730


def test_metrics_cover_pnl_costs_drawdown_and_clustered_exposure(planted):
    for arm in U.ARMS:
        m = planted["evaluation"]["arms_detail"][arm]["metrics"]
        for k in ("total_net_return", "total_cost", "max_drawdown", "mean_turnover", "cost_by_tier",
                  "effective_positions_mean", "max_cluster_weight", "mean_aggregate_beta", "stress_total_net_return",
                  "baseline_total_return", "forced_delisting_exits"):
            assert m[k] is not None, k
        assert 1 <= m["effective_positions_mean"] <= planted["evaluation"]["arms"][arm]["size"]
    assert planted["plan"]["arms"]["broad"]["size"] == 50 and planted["plan"]["arms"]["narrow"]["size"] == 8


def test_every_arm_counts_in_the_cumulative_population(tmp_path):
    root = str(tmp_path / "re")
    assert U.run(root, "planted", 7)["exit_code"] == 0
    out = U.run(root, "noise", 7)
    assert out["exit_code"] == 0
    ev = json.load(open(out["evaluation_path"], encoding="utf-8"))
    assert ev["population"]["n_trials"] == 4 and sorted(U.ComparisonRegister(root).state()["trials"]) == [
        "CMP-000001", "CMP-000002", "CMP-000003", "CMP-000004"]


# ============================================================================ pre-registration and the register
def test_the_plan_and_both_arms_are_registered_before_anything_runs(planted):
    ev = [json.loads(l) for l in open(os.path.join(planted["root"], "comparison", "register.jsonl"), encoding="utf-8")]
    assert [e["type"] for e in ev] == ["PLAN_REGISTERED", "ARM_STARTED", "ARM_RESULT", "ARM_STARTED", "ARM_RESULT"]
    reg = ev[0]
    assert reg["trial_ids"] == {"narrow": "CMP-000001", "broad": "CMP-000002"}
    plan = reg["plan"]
    for k in ("window", "screen", "arms", "datasets", "config", "power", "decision_rule", "members"):
        assert k in plan
    assert plan["power"]["min_holdout_bars"] <= plan["window"]["holdout_bars"]


def test_duplicates_need_a_retest_reason_and_plans_are_never_overwritten(planted, tmp_path):
    root = str(tmp_path / "reg")
    reg = U.ComparisonRegister(root)
    plan = planted["plan"]
    first = reg.register_plan("cmp.a", plan)
    assert reg.register_plan("cmp.a", plan) == first  # idempotent
    with pytest.raises(U.PlanConflict):
        reg.register_plan("cmp.a", dict(plan, seed=8))
    with pytest.raises(U.DuplicatePlan):
        reg.register_plan("cmp.b", plan)
    with pytest.raises(U.PlanInvalid):
        reg.register_plan("cmp.c", dict(plan, seed=9), retest_reason="not a repeat of anything")
    with pytest.raises(U.PlanInvalid):
        reg.register_plan("cmp.b", plan, retest_reason="short")
    again = reg.register_plan("cmp.b", plan, retest_reason="rerun after a harness fix, all arms counted")
    assert again["retest_of"] == "cmp.a" and again["trial_ids"] == {"narrow": "CMP-000003", "broad": "CMP-000004"}
    with pytest.raises(U.TrialStateError):
        reg.record_arm("CMP-000001", 0.1, 10, "x")  # never started
    with pytest.raises(U.PopulationIncomplete):
        reg.population_kwargs("p")


def test_repeating_a_run_creates_no_arms_and_rewrites_nothing(tmp_path):
    root = tmp_path / "re"
    assert U.run(str(root), "planted", 7)["exit_code"] == 0
    before = _tree(root, skip=("reports",))
    out = U.run(str(root), "planted", 7)
    assert out["exit_code"] == 0 and out["evaluation_written"] is False
    after = _tree(root, skip=("reports",))
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    assert changed <= {"jobs.jsonl", "state.json"}  # RL0's cycle start and end records only
    assert len(U.ComparisonRegister(str(root)).state()["trials"]) == 2
    assert all(j["attempts"] == 1 for j in J.JobStore(str(root)).verify()["jobs"].values())


def test_a_run_interrupted_mid_arm_resumes_without_duplicates(guarded):
    root = guarded / "re"
    crash = py(f"""
        import os, sys
        sys.path.insert(0, {APP!r})
        from core import universe_comparison as U
        U.ComparisonRegister.record_arm = lambda *a, **k: os._exit(7)   # outcome written, result not recorded
        U.run({str(root)!r}, "planted", 7)
    """)
    assert crash.returncode == 7, crash.stderr
    out = U.run(str(root), "planted", 7)
    assert out["exit_code"] == 0, out
    ev = [json.loads(l) for l in open(root / "comparison" / "register.jsonl", encoding="utf-8")]
    assert [sum(e["type"] == t for e in ev) for t in ("PLAN_REGISTERED", "ARM_STARTED", "ARM_RESULT")] == [1, 2, 2]


def test_a_tampered_register_halts_and_stays_refused(tmp_path):
    root = tmp_path / "re"
    assert U.run(str(root), "planted", 7)["exit_code"] == 0
    p = root / "comparison" / "register.jsonl"
    p.write_bytes(p.read_bytes().replace(b'"type":"ARM_RESULT"', b'"type":"ARM_RESULT" ', 1))
    out = U.run(str(root), "planted", 7)
    assert out["exit_code"] == O.EXIT_HALTED and out["status"] == "FAILED_INTEGRITY"
    assert U.run(str(root), "planted", 7)["status"] == "REFUSED_HALTED"


def test_an_altered_outcome_is_detected():
    with pytest.raises(J.IntegrityError):
        U.read_outcome(os.devnull, "CMP-000001")


def test_an_altered_outcome_file_fails_closed(planted, tmp_path):
    ids = planted["out"]["trial_ids"]
    src = U._outcome_path(planted["root"], planted["out"]["plan_id"], ids["broad"])
    dst = tmp_path / "x.json"
    rec = json.loads(open(src, encoding="utf-8").read())
    rec["series"]["net"][0] += 0.01
    dst.write_text(J.canonical(rec))
    with pytest.raises(J.IntegrityError):
        U.read_outcome(str(dst), ids["broad"])


# ============================================================================ command line and fail-closed behaviour
def test_the_command_line_run_compares_and_reports(guarded):
    root = guarded / "re"
    code, out, p = cli("--state-dir", str(root), "run", "--world", "planted", "--seed", "7")
    assert code == 0, p.stdout + p.stderr
    assert out["status"] == "COMPARED" and out["research_only"] and out["synthetic"]
    assert "refused" in out["promotion"] and set(out["pending_decisions"]) == set(U.PENDING_DECISIONS)
    assert out["power"]["min_holdout_bars"] == 265 and len(out["arms"]["narrow"]) == 8
    code, st, _ = cli("--state-dir", str(root), "status", "--plan", out["plan_id"])
    assert code == 0 and st["evaluation"]["label"] == out["label"]


def test_pause_and_halt_refuse_before_anything_is_written(tmp_path):
    root = tmp_path / "re"
    O.pause(str(root), "test")
    before = _tree(root)
    out = U.run(str(root), "planted", 7)
    assert out["exit_code"] == O.EXIT_PAUSED and out["status"] == "REFUSED_PAUSED" and _tree(root) == before
    O.resume(str(root))
    O.write_halt(str(root), ["test"], datetime.now(timezone.utc))
    before = _tree(root)
    out = U.run(str(root), "planted", 7)
    assert out["exit_code"] == O.EXIT_HALTED and out["status"] == "REFUSED_HALTED" and _tree(root) == before


def test_a_held_runner_lock_fails_closed(tmp_path):
    root = tmp_path / "re"
    os.makedirs(root)
    lock = J.instance_lock(str(root / O.LOCK_FILE))
    assert lock.acquire()
    try:
        out = U.run(str(root), "planted", 7)
    finally:
        lock.release()
    assert out["exit_code"] == O.EXIT_LOCKED and out["status"] == "FAILED_CYCLE"
    assert not (root / "comparison" / out["plan_id"]).exists()


def test_an_explicit_isolated_state_folder_is_required(guarded, monkeypatch):
    monkeypatch.setenv("OF2_STATE_DIR", str(guarded / "default_state"))
    code, out, _ = cli("run")
    assert code == O.EXIT_REFUSED and "explicit --state-dir" in out["reason"]
    assert not (guarded / "default_state").exists()
    inside = os.path.join(APP, "state", "research_engine_comparison_refusal_probe")
    code, out, _ = cli("--state-dir", inside, "run")
    assert code == O.EXIT_REFUSED and "outside the app's" in out["reason"] and not os.path.exists(inside)


def test_invalid_arm_sizes_are_refused_before_anything_is_written(tmp_path):
    root = tmp_path / "re"
    for n, b in ((4, 50), (8, 60), (10, 10)):
        out = U.run(str(root), "planted", 7, narrow=n, broad=b)
        assert out["exit_code"] == O.EXIT_REFUSED and out["status"] == "REFUSED_PLANINVALID"
    assert not root.exists()


# ============================================================================ labels and isolation
def test_every_output_is_synthetic_ineligible_and_unpromotable(planted):
    o = outcomes(planted)
    for rec in [planted["plan"], planted["evaluation"], o["narrow"], o["broad"]]:
        assert rec["research_only"] is True and rec["synthetic"] is True
        assert rec["eligible_for_profitability_claims"] is False and rec["eligible_for_promotion"] is False
        assert rec["confirmatory_eligible"] is False and "SYNTHETIC" in rec["evidence"]
    assert planted["evaluation"]["cost_model"].startswith("SIMULATED_UNCALIBRATED")
    assert set(planted["evaluation"]["pending_decisions"]) == {
        "venue_and_cost_basis", "cost_calibration", "confirmatory_dataset_cutoff", "public_data_source", "scheduling",
        "promotion"}
    assert not [n for n in dir(U) if "promot" in n.lower() and callable(getattr(U, n))]
    md = open(os.path.join(os.path.dirname(planted["out"]["evaluation_path"]), "evaluation.md"), encoding="utf-8").read()
    assert "RESEARCH-ONLY, SYNTHETIC DATA" in md and "never be promoted" in md


def test_the_harness_writes_only_inside_its_state_folder_and_not_the_rl3_register(tmp_path):
    root = tmp_path / "work" / "re"
    os.makedirs(root.parent)
    (root.parent / "other.txt").write_text("x")
    before = _tree(tmp_path)
    assert U.run(str(root), "noise", 3)["exit_code"] == 0
    after = _tree(tmp_path)
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    assert changed and all(k.startswith(os.path.join("work", "re") + os.sep) for k in changed)
    assert not (root / "candidates").exists() and not (root / "training").exists()


def test_importing_the_harness_loads_no_live_trading_or_network_code(guarded):
    p = py("""
        import json, sys
        before = set(sys.modules)
        import core.universe_comparison
        print(json.dumps(sorted(set(sys.modules) - before)))
    """)
    assert p.returncode == 0, p.stderr
    loaded = set(json.loads(p.stdout))
    bad = [m for m in loaded if m.startswith(("core.paper_trader", "core.trade_execution", "core.safety", "core.coinex",
                                              "core.core_data", "core.history", "core.venues", "core.forward",
                                              "core.live_data", "core.capital", "core.risk_manager", "core.selection",
                                              "core.data_manager", "requests", "urllib3", "ccxt", "websocket",
                                              "http.client", "urllib.request", "main", "run_paper", "streamlit"))]
    assert bad == []
    tree = ast.parse(open(os.path.join(APP, "core", "universe_comparison.py"), encoding="utf-8").read())
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names] + \
        [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if n.split(".")[0] in ("socket", "requests", "urllib", "urllib3", "http", "ssl",
                                                       "ccxt", "websocket", "websockets", "subprocess", "asyncio")]
    assert {n for n in names if n.startswith("core")} <= {
        "core.research_engine", "core.research_engine.jobs", "core.stats"}


def test_nothing_outside_the_tests_imports_the_harness():
    importers = []
    for d, dirs, files in os.walk(APP):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            path = os.path.join(d, fn)
            if fn.endswith(".py") and path != os.path.join(APP, "core", "universe_comparison.py"):
                if re.search(r"universe_comparison", open(path, encoding="utf-8", errors="replace").read()):
                    importers.append(os.path.relpath(path, APP).replace(os.sep, "/"))
    # approved (PAPER-WIRE): the offline paper-test evaluator is the one allowed importer
    # approved (P3 DEV-ESTIMATE): the offline DEV estimate reuses the screen, arm choice and decisions unchanged
    # approved (P4 ACCESS-PREP): the two-phase paper plan reuses the screen, arm choice, power and DSR unchanged
    assert importers in ([], ["core/paper_wire.py"], ["core/dev_estimate.py", "core/paper_wire.py"],
                         ["core/dev_estimate.py", "core/paper_access.py", "core/paper_wire.py"])


def test_live_trading_is_still_locked():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
