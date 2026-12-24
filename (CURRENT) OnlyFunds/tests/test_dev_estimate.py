"""DEV estimate (P3): fixture-only candidate list, cluster map and broad - narrow variance from intake EXPLORATION.

All data is generated at test time for fixture symbols (``ZZ…USDT``: three correlated groups plus pairs built to hit
each exclusion rule), imported through the intake into temporary folders and given a FIXTURE calibration. The 2024
windows and the pack's recommended rules are fixture configuration. Nothing is fetched.
"""
import ast
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from core import cost_calibration as CC
from core import dev_estimate as DE
from core import market_intake as MI
from core import paper_contract as PC
from core import paper_wire as PW
from core import universe_comparison as U
from core.research_engine import datasets as RD
from tests.test_market_intake import make_bundle, tree

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTC = timezone.utc
NOW = datetime(2026, 11, 9, 12, tzinfo=UTC)
NORMAL = tuple(f"ZZ{c}USDT" for c in "ABCDEFGHIJKL")
SPECIAL = ("ZZUSDCUSDT", "ZZWBTCUSDT", "ZZLATEUSDT", "ZZGONEUSDT", "ZZNOCOSTUSDT")   # the intake refuses gaps
YEAR = [date(2024, 1, 1) + timedelta(days=i) for i in range(366)]
DAYS = {s: YEAR for s in NORMAL + ("ZZUSDCUSDT", "ZZWBTCUSDT", "ZZNOCOSTUSDT")}
DAYS["ZZLATEUSDT"] = [d for d in YEAR if d >= date(2024, 9, 1)]
DAYS["ZZGONEUSDT"] = [d for d in YEAR if d <= date(2024, 10, 31)]
GROUP = {s: i // 4 for i, s in enumerate(NORMAL)}
CAL_SAMPLE = NORMAL + ("ZZUSDCUSDT", "ZZWBTCUSDT")
FEE = "FIXTURE: synthetic regular-tier fee schedule for the DEV-estimate tests; not evidence\n"


def _walks():
    out = {}
    g0 = np.random.Generator(np.random.PCG64(7))
    mkt, grp = g0.normal(0, 0.01, len(YEAR) + 1), g0.normal(0, 0.012, (3, len(YEAR) + 1))
    for i, s in enumerate(NORMAL + SPECIAL):
        g = np.random.Generator(np.random.PCG64(500 + i))
        if s == "ZZUSDCUSDT":
            r, level = g.normal(0, 0.0005, len(YEAR) + 1), 1.0
        else:
            r = 0.6 * mkt + grp[GROUP.get(s, i % 3)] + g.normal(0, 0.01 + 0.001 * i, len(YEAR) + 1)
            level = 20.0 * (1 + i)
        close = level * np.exp(np.cumsum(r))
        vol = 10 ** (4 + 0.15 * i) * np.exp(g.normal(0, 0.3, len(YEAR) + 1))
        u = g.random((len(YEAR) + 1, 2))
        for k, d in enumerate(YEAR):
            o, c = close[k], close[k + 1]
            out[(s, d)] = (o, max(o, c) * (1 + 0.01 * u[k, 0]), min(o, c) * (1 - 0.01 * u[k, 1]), c, vol[k])
    return out


WALK = _walks()


def walk_line(sym, d):
    o, h, lo, c, v = WALK[(sym, d)]
    t = int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp()) * 1000
    f = {"open_time": t, "open": f"{o:.6f}", "high": f"{h:.6f}", "low": f"{lo:.6f}", "close": f"{c:.6f}",
         "volume": f"{v:.4f}", "close_time": t + MI.DAY_MS - 1, "quote_volume": f"{v * c:.4f}", "count": 100,
         "taker_buy_volume": f"{v / 2:.4f}", "taker_buy_quote_volume": f"{v * c / 2:.4f}", "ignore": "0"}
    return ",".join(str(f[k]) for k in MI.ARCHIVE_HEADER.split(","))


def calibrate(root, intake, cal_state, sample=CAL_SAMPLE):
    os.makedirs(root)
    open(os.path.join(root, "fee_schedule.txt"), "w", newline="\n").write(FEE)
    st = MI.status(intake, now=NOW)
    plan = {"schema": CC.PLAN_SCHEMA, "method": {"id": CC.METHOD["id"], "version": CC.METHOD["version"]},
            "mode": "FIXTURE", "venue": "binance_spot", "quote": "USDT", "fee_basis": "regular_tier",
            "prepared_by": "fixture operator",
            "sample": {"role": "EXPLORATION", "window_end": "2024-12-31",
                       "symbols": {s: st["roles"]["EXPLORATION"]["series"][s]["fingerprint"] for s in sample}},
            "parameters": {"lookback_bars": 180, "impact_y": 1.0, "spread_floor_tiers": [
                {"min_adv_quote": 1e7, "floor_half_spread": 0.0002}, {"min_adv_quote": 0, "floor_half_spread": 0.001}]},
            "fee_evidence": {"path": "fee_schedule.txt", "sha256": hashlib.sha256(FEE.encode()).hexdigest(),
                             "kind": "regular_tier_fee_schedule_capture", "tier": "regular", "as_of": "2026-11-01",
                             "taker_per_side": 0.001, "maker_per_side": 0.001, "fixture": True},
            "budgets": {"max_symbols": 40, "max_total_bars": 1000000, "max_seconds": 120}}
    json.dump(plan, open(os.path.join(root, CC.PLAN_NAME), "w"), indent=1)
    pr = CC.preregister(root, intake, cal_state, now=NOW)
    assert pr["status"] == "PREREGISTERED", pr
    out = CC.run(pr["plan_sha256"], intake, cal_state, now=NOW)
    assert out["status"] == "COMPUTED", out
    return pr["plan_sha256"], out["calibration_sha256"]


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("dev_base")
    intake, cal = str(root / "intake"), str(root / "cal")
    out = MI.import_bundle(make_bundle(str(root / "bundle"), "EXPLORATION", DAYS, line=walk_line), intake, now=NOW)
    assert out["status"] == "ACCEPTED", out
    cplan, csha = calibrate(str(root / "calplan"), intake, cal)
    b = {"root": root, "intake": intake, "cal": cal, "cal_plan": cplan, "cal_sha": csha}
    b["dev"] = str(root / "dev_shared")
    b["first"] = DE.run(config(b, str(root / "cfg_shared")), intake, cal, b["dev"], now=NOW)
    assert b["first"]["status"] == "COMPUTED", b["first"]
    b["trees"] = (tree(intake), tree(cal))
    yield b
    assert (tree(intake), tree(cal)) == b["trees"], "the shared intake and calibration states are only ever read"


@pytest.fixture
def env(base, tmp_path):
    return dict(base, tmp=tmp_path, state=str(tmp_path / "dev"))


def default_config(b):
    return {"schema": DE.CONFIG_SCHEMA, "mode": "FIXTURE", "role": "EXPLORATION", "prepared_by": "fixture operator",
            "calibration": {"plan_sha256": b["cal_plan"], "calibration_sha256": b["cal_sha"]},
            "candidates": {"pool_date": "2024-12-31", "history_bars": 181, "volume_window": ["2024-07-04", "2024-12-31"],
                           "top_n": 10,
                           "excluded_bases": {"stablecoin_or_fiat": ["USDC", "FDUSD", "TUSD", "USDP", "DAI", "EUR"],
                                              "wrapped_or_staked": ["WBTC", "WBETH"], "commodity_backed": ["PAXG"],
                                              "leveraged": ["BTCUP", "BTCDOWN"]}},
            "clusters": {"window": ["2024-01-01", "2024-12-31"], "n_clusters": 3, "min_overlap_returns": 90},
            "arms": {"narrow": 5, "broad": 8},
            "windows": [{"id": "W1", "warmup_first": "2024-01-01", "eval_bars": 120},
                        {"id": "W2", "warmup_first": "2024-04-30", "eval_bars": 126}],
            "rules": {"signal": dict(PC.SIGNAL),
                      "screen": {"volume_lookback_bars": 90, "min_listing_age_bars": 120,
                                 "min_median_quote_volume": 100000.0, "excluded_symbols": []},
                      "risk": {"gross_cap": 1.0, "max_weight_per_pair": 0.2, "cluster_cap": 0.5, "beta_cap": 0.9,
                               "beta_lookback_bars": 90, "beta_min_obs": 30, "max_participation": 0.05,
                               "starting_capital": 25000.0}},
            "costs": {"delist_exit_multiplier": 3.0, "stress_multiplier": 2.0},
            "variance": {"method": "bartlett", "max_lag": 10, "min_total_bars": 100},
            "budgets": {"max_symbols": 50, "max_seconds": 300}}


def config(b, folder, over=None):
    os.makedirs(folder, exist_ok=True)
    cfg = default_config(b)
    if over:
        over(cfg)
    with open(os.path.join(folder, DE.CONFIG_NAME), "w", newline="\n") as f:
        json.dump(cfg, f, indent=1)
    return folder


def codes(out):
    return sorted({p["code"] for p in out["problems"]})


def run(env, over=None, intake=None, cal=None, state=None, name="cfg"):
    return DE.run(config(env, str(env["tmp"] / name), over), intake or env["intake"], cal or env["cal"],
                  state or env["state"], now=NOW)


def stored(state, sha, name):
    return json.load(open(os.path.join(state, "runs", sha, name), encoding="utf-8"))


def no_runs(state):
    return not os.path.exists(os.path.join(state, "runs"))


def refused(fn, code):
    with pytest.raises(MI.Refusal) as e:
        fn()
    assert e.value.code == code, e.value
    return e.value


def copy_intake(env):
    dst = str(env["tmp"] / "intake_copy")
    shutil.copytree(env["intake"], dst, ignore=shutil.ignore_patterns("intake.lock"))
    return dst


def segment_path(intake, symbol):
    for d, _, fs in os.walk(os.path.join(intake, "batches")):
        if symbol + ".csv" in fs:
            return os.path.join(d, symbol + ".csv")
    raise AssertionError(symbol)


def add_symbol(intake, root, sym="ZZNEWUSDT"):
    days = [date(2024, 12, 29), date(2024, 12, 30), date(2024, 12, 31)]
    line = lambda s, d: walk_line("ZZAUSDT", d)   # noqa: E731
    out = MI.import_bundle(make_bundle(root, "EXPLORATION", {sym: days}, line=line), intake, now=NOW)
    assert out["status"] == "ACCEPTED", out


# ======================================================================== the fixture run
def test_fixture_run_writes_labelled_dev_outputs(env):
    out = env["first"]
    sha = out["config_sha256"]
    d = os.path.join(env["dev"], "runs", sha)
    assert sorted(os.listdir(d)) == sorted([DE.CONFIG_NAME, "report.json", *DE.OUTPUTS])
    est = stored(env["dev"], sha, "dev_estimate.json")
    for name in DE.OUTPUTS:
        doc = stored(env["dev"], sha, name)
        assert doc["label"] == DE.LABEL and "DEV / FIXTURE ONLY" in doc["label"]
        assert all(doc[k] is False for k in DE.FLAGS_FALSE)
    assert est["mode"] == "FIXTURE" and est["role"] == "EXPLORATION"
    pi = est["power_inputs"]
    assert pi["sd_per_bar"] > 0 and pi["variance_inflation"] >= 1.0 and "D-P5" in pi["effect_per_bar"]
    assert est["pooled"]["n_bars"] == 120 + 126
    assert [w["eval"] for w in est["windows"]] == [["2024-04-30", "2024-08-27"], ["2024-08-28", "2024-12-31"]]
    assert est["config"] == default_config(env) and est["assumptions"] and est["decisions_left_open"]
    assert est["costs"]["calibration_mode"] == "FIXTURE"
    assert set(est["costs"]["status"].values()) == {CC.UNCALIBRATED}
    rep = stored(env["dev"], sha, "report.json")
    assert rep["inputs"]["pool_fingerprints"] == {s: v["fingerprint"] for s, v in
                                                  MI.status(env["intake"], now=NOW)["roles"]["EXPLORATION"]
                                                  ["series"].items()}
    assert rep["inputs"]["calibration"]["calibration_sha256"] == env["cal_sha"]
    assert rep["source_sha256"] == PC.source_hashes(DE.SOURCES)
    assert rep["outputs"] == {n: hashlib.sha256(open(os.path.join(d, n), "rb").read()).hexdigest()
                              for n in [DE.CONFIG_NAME, *DE.OUTPUTS]}


def test_candidate_list_and_every_exclusion_reason(env):
    c = stored(env["dev"], env["first"]["config_sha256"], "candidates.json")
    ex = {s: e["code"] for s, e in c["excluded"].items()}
    assert {s: ex[s] for s in SPECIAL} == {
        "ZZUSDCUSDT": "CATEGORY_EXCLUDED", "ZZWBTCUSDT": "CATEGORY_EXCLUDED", "ZZLATEUSDT": "INSUFFICIENT_HISTORY",
        "ZZGONEUSDT": "NO_BAR_ON_POOL_DATE", "ZZNOCOSTUSDT": "NO_CALIBRATED_COST"}
    assert c["excluded"]["ZZUSDCUSDT"]["category"] == "stablecoin_or_fiat"
    assert c["excluded"]["ZZWBTCUSDT"]["category"] == "wrapped_or_staked"
    assert "122 unbroken" in c["excluded"]["ZZLATEUSDT"]["detail"]        # 2024-09-01 .. 2024-12-31
    assert sorted(s for s, e in ex.items() if e == "BELOW_TOP_N") == sorted(set(NORMAL) - {
        r["symbol"] for r in c["candidates"]}) and len(c["candidates"]) == 10
    vols = [r["median_quote_volume"] for r in c["candidates"]]
    assert vols == sorted(vols, reverse=True) and [r["rank"] for r in c["candidates"]] == list(range(1, 11))
    assert c["pool"]["size"] == len(NORMAL) + len(SPECIAL)
    # the median is over 2024-07-04 .. 2024-12-31 only
    top = c["candidates"][0]["symbol"]
    q = [WALK[(top, d)][3] * WALK[(top, d)][4] for d in YEAR if d >= date(2024, 7, 4)]
    assert c["candidates"][0]["median_quote_volume"] == pytest.approx(float(np.median(q)), rel=1e-6)


def test_candidate_rules_ties_unbroken_history_and_fixture_base_matching():
    day = lambda d: PC.day_ms(d)   # noqa: E731
    mk = lambda days, v=1.0: [{"created_at": day(d), "open": 1, "high": 1, "low": 1, "close": 2.0, "volume": v}  # noqa
                              for d in days]
    end = date(2024, 12, 31)
    run_days = [end - timedelta(days=i) for i in range(9, -1, -1)]
    assert DE.unbroken_bars(mk(run_days), day(end)) == 10
    assert DE.unbroken_bars(mk([d for d in run_days if d != date(2024, 12, 27)]), day(end)) == 4
    assert DE.unbroken_bars(mk(run_days[:-1]), day(end)) == 0
    assert DE.base_asset("ZZUSDCUSDT", "FIXTURE") == "USDC" and DE.base_asset("USDCUSDT", "REAL") == "USDC"
    cfg = {"mode": "FIXTURE", "candidates": {"pool_date": "2024-12-31", "history_bars": 5,
                                             "volume_window": ["2024-12-27", "2024-12-31"], "top_n": 2,
                                             "excluded_bases": {k: [] for k in DE.CATEGORIES}}}
    rows = {"ZZBUSDT": mk(run_days, 5.0), "ZZAUSDT": mk(run_days, 5.0), "ZZCUSDT": mk(run_days, 9.0)}
    costs = {"half_spread": {s: 0.001 for s in rows}, "sigma_daily": {s: 0.02 for s in rows}}
    out = DE.build_candidates(cfg, rows, {s: "0" * 64 for s in rows}, costs)
    assert [r["symbol"] for r in out["candidates"]] == ["ZZCUSDT", "ZZAUSDT"]      # tie broken by symbol
    assert out["excluded"] == {"ZZBUSDT": {"code": "BELOW_TOP_N", "rank": 3,
                                           "detail": "rank 3 by median quote volume; top 2 kept"}}
    zero = DE.build_candidates(cfg, {"ZZAUSDT": mk(run_days, 0.0)}, {"ZZAUSDT": "0" * 64},
                               {"half_spread": {"ZZAUSDT": 0.001}, "sigma_daily": {"ZZAUSDT": 0.02}})
    assert zero["excluded"]["ZZAUSDT"]["code"] == "ZERO_VOLUME" and not zero["candidates"]


def test_clusters_follow_the_declared_rule_and_match_scipy(env):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    cl = stored(env["dev"], env["first"]["config_sha256"], "clusters.json")
    syms, rho = cl["symbols"], np.array(cl["correlation"])
    assert syms == sorted(syms) and np.allclose(rho, rho.T) and np.all(np.diag(rho) == 1.0)
    groups = {}
    for s, k in cl["clusters"].items():
        groups.setdefault(k, set()).add(s)
    assert sorted(map(sorted, groups.values())) == sorted(sorted(s for s in syms if GROUP[s] == g) for g in
                                                          {GROUP[s] for s in syms})       # the planted groups
    z = linkage(squareform(1.0 - rho, checks=False), method="average")
    sp = fcluster(z, 3, criterion="maxclust")
    assert sorted(map(sorted, groups.values())) == sorted(sorted(s for s, k in zip(syms, sp) if k == j)
                                                          for j in set(sp))
    assert [min(m) for m in cl["members"]] == sorted(min(m) for m in cl["members"])    # labels by smallest symbol
    assert cl["correlation_sha256"] == DE.sha_obj(cl["correlation"])
    # the correlations are the declared ones: daily log returns, pairwise complete, Pearson
    a, b = syms[0], syms[1]
    la = np.log([WALK[(a, d)][3] for d in YEAR])
    lb = np.log([WALK[(b, d)][3] for d in YEAR])
    assert cl["correlation"][0][1] == pytest.approx(float(np.corrcoef(np.diff(la), np.diff(lb))[0, 1]), abs=1e-5)


def test_average_linkage_breaks_ties_by_symbol_and_ignores_input_order():
    syms = ["ZZDUSDT", "ZZBUSDT", "ZZCUSDT", "ZZAUSDT"]
    d = np.ones((4, 4)) - np.eye(4)                       # every distance ties
    out = DE.average_linkage(syms, d, 2)
    assert out["merges"][0]["a"] == ["ZZAUSDT"] and out["merges"][0]["b"] == ["ZZBUSDT"]
    assert out["merges"][1]["a"] == ["ZZAUSDT", "ZZBUSDT"] and out["merges"][1]["b"] == ["ZZCUSDT"]
    assert out["clusters"] == {"ZZAUSDT": 0, "ZZBUSDT": 0, "ZZCUSDT": 0, "ZZDUSDT": 1}
    g = np.random.Generator(np.random.PCG64(3))
    x = g.normal(size=(6, 40))
    syms = [f"ZZ{c}USDT" for c in "FEDCBA"]
    dist = 1.0 - np.corrcoef(x)
    perm = [5, 3, 1, 0, 2, 4]
    a = DE.average_linkage(syms, dist, 3)
    b = DE.average_linkage([syms[i] for i in perm], dist[np.ix_(perm, perm)], 3)
    assert a == b


def test_runs_are_deterministic_and_repeats_write_nothing(env):
    other = run(env)
    assert other["status"] == "COMPUTED" and other["config_sha256"] == env["first"]["config_sha256"]
    sha = other["config_sha256"]
    for name in [DE.CONFIG_NAME, *DE.OUTPUTS]:
        assert open(os.path.join(env["state"], "runs", sha, name), "rb").read() == \
            open(os.path.join(env["dev"], "runs", sha, name), "rb").read(), name
    before = tree(env["state"])
    again = run(env)
    assert again["status"] == "ALREADY_COMPUTED" and again["exit_code"] == 0 and tree(env["state"]) == before
    v = DE.verify(sha, env["intake"], env["cal"], env["state"], now=NOW)
    assert v["status"] == "VERIFIED" and tree(env["state"]) == before
    st = DE.status(env["state"], now=NOW)
    assert st["runs"][sha]["complete"] and st["runs"][sha]["power_inputs"] == again["power_inputs"]


def test_cost_aware_paired_series_reuse_the_evaluator_simulation(env):
    sha = env["first"]["config_sha256"]
    ser = stored(env["dev"], sha, "dev_series.json")
    cl = stored(env["dev"], sha, "clusters.json")
    cfg = default_config(env)
    _, costs = DE.load_costs(cfg, env["cal"])
    rows = read_rows(env["intake"])
    for w, win in zip(ser["windows"], cfg["windows"]):
        s = w["series"]
        assert len(s["open_ms"]) == win["eval_bars"] and s["open_ms"] == sorted(s["open_ms"])
        assert np.allclose(s["diff_net"], np.array(s["broad_net"]) - np.array(s["narrow_net"]), atol=0)
        assert np.allclose(s["diff_net"], np.array(s["diff_gross"]) - np.array(s["diff_cost"]), atol=1e-12)
        assert sum(s["narrow_cost"]) > 0 and sum(s["broad_cost"]) > 0 and min(s["narrow_cost"]) >= 0
        for arm in U.ARMS:
            m = w["arm_metrics"][arm]
            assert m["stress_total_net_return"] < m["total_net_return"] and m["total_cost"] > 0
        assert w["arms"]["narrow"]["symbols"] == w["arms"]["broad"]["symbols"][:5]
        # the same numbers from the evaluator's simulation, called directly
        w0 = date.fromisoformat(win["warmup_first"])
        panel = DE.window_panel(cl["symbols"], cl["clusters"], rows, w0,
                                w0 + timedelta(days=120 + win["eval_bars"] - 1))
        ca = PW.cost_arrays(panel, costs)
        direct = PW.simulate(panel, w["arms"]["broad"]["symbols"], 120, 120 + win["eval_bars"], cfg["rules"], ca)
        assert direct["net"].tolist() == s["broad_net"]
    est = stored(env["dev"], sha, "dev_estimate.json")
    allv = [v for w in ser["windows"] for v in w["series"]["diff_net"]]
    assert est["pooled"]["sd_per_bar"] == pytest.approx(float(np.std(allv, ddof=1)), rel=1e-12)
    assert est["pooled"]["mean_diff_net_stress"] != est["pooled"]["mean"]


def read_rows(intake):
    reader = MI.IntakeState(intake).reader()
    out = {s: RD.csv_to_rows(reader.read_series("EXPLORATION", s)["csv"]) for (r, s) in reader.ledger["series"]}
    reader.confirm()
    return out


def test_window_screen_and_arms_use_warm_up_bars_only(env):
    cfg = default_config(env)
    _, costs = DE.load_costs(cfg, env["cal"])
    cl = stored(env["dev"], env["first"]["config_sha256"], "clusters.json")
    rows = read_rows(env["intake"])
    win = cfg["windows"][0]
    cut = PC.day_ms(date(2024, 4, 29))                      # last warm-up bar of W1
    later = {s: [dict(r, volume=r["volume"] * (1000 if i % 2 else 0.001)) if r["created_at"] > cut else r
                 for i, r in enumerate(rr)] for s, rr in rows.items()}
    P1, a = DE.run_window(cfg, win, cl["clusters"], rows, costs)
    P2, b = DE.run_window(cfg, win, cl["clusters"], later, costs)
    assert not P1 and not P2
    assert a["screen"] == b["screen"] and a["arms"] == b["arms"]
    assert a["series"]["diff_net"] != b["series"]["diff_net"]    # the evaluation does use later bars


# ======================================================================== variance inflation
def test_variance_inflation_from_autocorrelation_floored_at_one():
    g = np.random.Generator(np.random.PCG64(11))
    iid = g.normal(0, 0.01, 5000).tolist()
    v = DE.variance_estimate([iid], 10)
    assert v["variance_inflation"] >= 1.0 and abs(v["variance_inflation_raw"] - 1.0) < 0.15
    assert v["sd_per_bar"] == pytest.approx(float(np.std(iid, ddof=1)), rel=1e-12)

    def ar(phi, n=20000):
        e, x = g.normal(0, 0.01, n), np.zeros(n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        return x.tolist()
    pos = DE.variance_estimate([ar(0.5)], 10)
    expect = 1 + 2 * sum((1 - k / 11) * 0.5 ** k for k in range(1, 11))
    assert pos["variance_inflation"] == pytest.approx(expect, abs=0.15) and pos["variance_inflation"] > 1.5
    assert pos["sd_effective"] == pytest.approx(pos["sd_per_bar"] * pos["variance_inflation"] ** 0.5)
    neg = DE.variance_estimate([ar(-0.5)], 10)
    assert neg["variance_inflation_raw"] < 1.0 and neg["variance_inflation"] == 1.0 and neg["floored"]
    with pytest.raises(ValueError):
        DE.variance_estimate([[0.01] * 50], 5)


def test_autocorrelation_lags_never_cross_a_window_boundary():
    a = [0.0] * 20 + [1.0] * 20                   # each window trends up; joined, the jump down would add lag-1 terms
    b = [1.0] * 20 + [0.0] * 20
    sep = DE.variance_estimate([a, b], 3)
    joined = DE.variance_estimate([a + b], 3)
    allv = a + b
    m = sum(allv) / len(allv)
    ss = sum((x - m) ** 2 for x in allv)
    lag1 = sum((w[t] - m) * (w[t + 1] - m) for w in (a, b) for t in range(len(w) - 1)) / ss
    assert sep["acf"][0] == pytest.approx(lag1) and sep["acf"] != joined["acf"]
    assert sep["sd_per_bar"] == joined["sd_per_bar"]


# ======================================================================== refusals: configuration and data
def _set(path, value):
    def f(cfg):
        node = cfg
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value
    return f


@pytest.mark.parametrize("over,code", [
    (_set(["mode"], "REAL"), "REAL_DEV_DISABLED"),
    (_set(["role"], "WARMUP"), "ROLE_REFUSED"),
    (_set(["role"], "HOLDOUT"), "HOLDOUT_SEALED"),
    (_set(["role"], "CONSUMED"), "ROLE_REFUSED"),
    (_set(["candidates", "pool_date"], "2025-01-31"), "ROLE_REFUSED"),
    (_set(["clusters", "window"], ["2024-01-01", "2025-03-01"]), "ROLE_REFUSED"),
    (_set(["windows"], [{"id": "W9", "warmup_first": "2024-10-01", "eval_bars": 120}]), "ROLE_REFUSED"),
    (_set(["windows"], [{"id": "A", "warmup_first": "2024-01-01", "eval_bars": 120},
                        {"id": "B", "warmup_first": "2024-03-01", "eval_bars": 60}]), "WINDOW_OVERLAP"),
    (_set(["candidates", "volume_window"], ["2024-07-04", "2024-12-30"]), "CONFIG_SCHEMA"),
    (_set(["candidates", "volume_window"], ["2024-01-01", "2024-12-31"]), "CONFIG_SCHEMA"),
    (_set(["arms", "narrow"], 4), "CONFIG_SCHEMA"),
    (_set(["arms", "broad"], 51), "CONFIG_SCHEMA"),
    (_set(["variance", "max_lag"], 120), "CONFIG_SCHEMA"),
    (_set(["variance", "method"], "newey"), "CONFIG_SCHEMA"),
    (_set(["rules", "screen", "volume_lookback_bars"], 121), "CONFIG_SCHEMA"),
    (_set(["rules", "signal", "lookback"], 2), "CONFIG_SCHEMA"),
    (_set(["candidates", "excluded_bases", "leveraged"], ["USDC"]), "CONFIG_SCHEMA"),
    (lambda cfg: cfg.pop("budgets"), "CONFIG_SCHEMA"),
])
def test_invalid_configurations_are_rejected_before_any_read(env, over, code):
    out = run(env, over)
    assert out["status"] == "REJECTED" and out["exit_code"] == DE.EXIT_REJECTED and code in codes(out), out
    assert no_runs(env["state"])


@pytest.mark.parametrize("over,code", [
    (_set(["candidates", "top_n"], 5), "INSUFFICIENT_PAIRS"),                  # 5 candidates: no broad arm
    (_set(["clusters", "n_clusters"], 11), "INSUFFICIENT_PAIRS"),             # more clusters than candidates
    (_set(["clusters", "min_overlap_returns"], 400), "INSUFFICIENT_OVERLAP"),
    (_set(["rules", "screen", "min_median_quote_volume"], 1e12), "INSUFFICIENT_PAIRS"),
    (_set(["variance", "min_total_bars"], 1000), "INSUFFICIENT_BARS"),
    (_set(["budgets", "max_symbols"], 5), "BUDGET_EXCEEDED"),
    (_set(["budgets", "max_seconds"], 1e-9), "BUDGET_EXCEEDED"),
    (_set(["calibration", "plan_sha256"], "0" * 64), "INPUT_MISSING"),
    (_set(["calibration", "calibration_sha256"], "0" * 64), "INPUT_MISMATCH"),
])
def test_insufficient_data_and_wrong_pins_are_rejected_with_nothing_written(env, over, code):
    out = run(env, over)
    assert out["status"] == "REJECTED" and code in codes(out), out
    assert no_runs(env["state"])


def test_degenerate_series_are_rejected():
    day = lambda d: PC.day_ms(d)   # noqa: E731
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(100)]
    rows = {"ZZAUSDT": [{"created_at": day(d), "close": 5.0} for d in days],
            "ZZBUSDT": [{"created_at": day(d), "close": 5.0 + 0.1 * (i % 3)} for i, d in enumerate(days)]}
    P, _, _ = DE.correlations(sorted(rows), rows, days[0], days[-1], 10)
    assert [p["code"] for p in P] == ["DEGENERATE_SERIES"] and P[0]["file"] == "ZZAUSDT"


def test_an_arm_that_never_trades_is_rejected(env, monkeypatch):
    real = U.decide

    def flat(*a, **k):
        d = real(*a, **k)
        return dict(d, weights=np.zeros_like(d["weights"]))
    monkeypatch.setattr(U, "decide", flat)
    out = run(env)
    assert out["status"] == "REJECTED" and codes(out) == ["NO_EXPOSURE"] and no_runs(env["state"])


def test_a_constant_difference_series_is_rejected(env, monkeypatch):
    monkeypatch.setattr(DE, "variance_estimate", lambda w, l: (_ for _ in ()).throw(ValueError("constant")))
    out = run(env)
    assert out["status"] == "REJECTED" and codes(out) == ["DEGENERATE_SERIES"] and no_runs(env["state"])


def test_mixed_inputs_are_refused(env, monkeypatch):
    intake = str(env["tmp"] / "mixed")
    days = [date(2024, 12, 30), date(2024, 12, 31)]
    line = lambda s, d: walk_line("ZZAUSDT", d)   # noqa: E731
    out = MI.import_bundle(make_bundle(str(env["tmp"] / "mb"), "EXPLORATION", {"ZZAUSDT": days, "BTCUSDT": days},
                                       line=line), intake, now=NOW)
    assert out["status"] == "ACCEPTED", out
    got = run(env, intake=intake)
    assert got["status"] == "REJECTED" and codes(got) == ["MIXED_INPUTS"] and no_runs(env["state"])
    monkeypatch.setattr(CC, "FIXTURE", "NOT_THIS_MODE")          # the pinned run now reads as non-fixture
    P, _ = DE.load_costs(default_config(env), env["cal"])
    assert [p["code"] for p in P] == ["MIXED_INPUTS"]


# ======================================================================== refusals: integrity and changed inputs
def test_an_altered_segment_is_refused_and_nothing_is_written(env):
    intake = copy_intake(env)
    p = segment_path(intake, "ZZCUSDT")
    data = open(p, "rb").read()
    last = data[-2:-1]
    assert last.isdigit()
    altered = data[:-2] + str((int(last) + 1) % 10).encode() + b"\n"       # one digit of the last bar
    assert altered != data
    open(p, "wb").write(altered)
    refused(lambda: run(env, intake=intake), "STATE_INTEGRITY")
    assert no_runs(env["state"])


def test_an_intake_change_during_the_command_is_refused(env, monkeypatch):
    intake = copy_intake(env)
    real, seen = MI.SeriesReader.read_series, []

    def racing(self, role, symbol):
        out = real(self, role, symbol)
        if not seen:
            seen.append(symbol)
            add_symbol(intake, str(env["tmp"] / "race_bundle"))
        return out
    monkeypatch.setattr(MI.SeriesReader, "read_series", racing)
    refused(lambda: run(env, intake=intake), "STATE_CHANGED")
    assert no_runs(env["state"])


def test_a_calibration_change_during_the_command_is_refused(env, monkeypatch):
    real, calls = DE.load_costs, []

    def changing(cfg, cal):
        P, c = real(cfg, cal)
        calls.append(1)
        return (P, dict(c, fee_per_side=0.5)) if len(calls) > 1 else (P, c)
    monkeypatch.setattr(DE, "load_costs", changing)
    refused(lambda: run(env), "STATE_CHANGED")
    assert no_runs(env["state"])


def test_inputs_changed_after_a_run_are_refused_by_run_and_verify(env):
    intake = copy_intake(env)
    sha = run(env, intake=intake)["config_sha256"]
    before = tree(env["state"])
    add_symbol(intake, str(env["tmp"] / "late_bundle"))
    refused(lambda: run(env, intake=intake), "INPUT_CHANGED")
    refused(lambda: DE.verify(sha, intake, env["cal"], env["state"], now=NOW), "INPUT_CHANGED")
    assert tree(env["state"]) == before


def test_tampered_outputs_and_changed_sources_are_refused(env, monkeypatch):
    sha = run(env)["config_sha256"]
    real = PC.source_hashes
    monkeypatch.setattr(PC, "source_hashes", lambda files: dict(real(files), **{"core/dev_estimate.py": "0" * 64}))
    refused(lambda: DE.verify(sha, env["intake"], env["cal"], env["state"], now=NOW), "METHOD_SOURCE_CHANGED")
    refused(lambda: run(env), "METHOD_SOURCE_CHANGED")
    monkeypatch.setattr(PC, "source_hashes", real)
    p = os.path.join(env["state"], "runs", sha, "dev_estimate.json")
    os.chmod(p, 0o644)
    open(p, "ab").write(b" ")
    refused(lambda: DE.verify(sha, env["intake"], env["cal"], env["state"], now=NOW), "STATE_INTEGRITY")
    refused(lambda: run(env), "STATE_INTEGRITY")
    assert DE.status(env["state"], now=NOW)["status"] == "INTEGRITY_FAILURE"


def test_a_consistent_forgery_is_caught_by_recomputation(env):
    sha = run(env)["config_sha256"]
    d = os.path.join(env["state"], "runs", sha)
    est = json.load(open(os.path.join(d, "dev_estimate.json")))
    est["power_inputs"]["sd_per_bar"] = 0.001
    data = MI._json_bytes(est)
    os.remove(os.path.join(d, "dev_estimate.json"))
    open(os.path.join(d, "dev_estimate.json"), "wb").write(data)
    rep = json.load(open(os.path.join(d, "report.json")))
    rep["outputs"]["dev_estimate.json"] = hashlib.sha256(data).hexdigest()
    os.remove(os.path.join(d, "report.json"))
    open(os.path.join(d, "report.json"), "wb").write(MI._json_bytes(rep))
    refused(lambda: DE.verify(sha, env["intake"], env["cal"], env["state"], now=NOW), "OUTPUT_MISMATCH")


def test_verify_of_an_unknown_run_is_rejected(env):
    assert codes(DE.verify("0" * 64, env["intake"], env["cal"], env["state"], now=NOW)) == ["NOT_COMPUTED"]
    assert codes(DE.verify("nope", env["intake"], env["cal"], env["state"], now=NOW)) == ["NOT_COMPUTED"]


# ======================================================================== command line and isolation
def _cli(*args):
    return subprocess.run([sys.executable, "-m", "core.dev_estimate", *args], cwd=APP, capture_output=True, text=True,
                          timeout=600, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def test_the_command_line_runs_verifies_and_refuses(env):
    cfg = config(env, str(env["tmp"] / "cli_cfg"))
    S, C, D = env["intake"], env["cal"], env["state"]
    p = _cli("--state-dir", D, "run", "--config", cfg, "--intake-state", S, "--calibration-state", C)
    out = json.loads(p.stdout)
    assert p.returncode == 0 and out["status"] == "COMPUTED", p.stdout + p.stderr
    p = _cli("--state-dir", D, "run", "--config", cfg, "--intake-state", S, "--calibration-state", C)
    assert p.returncode == 0 and json.loads(p.stdout)["status"] == "ALREADY_COMPUTED"
    p = _cli("--state-dir", D, "verify", "--run", out["config_sha256"], "--intake-state", S, "--calibration-state", C)
    assert p.returncode == 0 and json.loads(p.stdout)["status"] == "VERIFIED"
    p = _cli("--state-dir", D, "status")
    assert p.returncode == 0 and out["config_sha256"] in json.loads(p.stdout)["runs"]
    bad = config(env, str(env["tmp"] / "cli_bad"), _set(["role"], "HOLDOUT"))
    p = _cli("--state-dir", D, "run", "--config", bad, "--intake-state", S, "--calibration-state", C)
    assert p.returncode == 2 and codes(json.loads(p.stdout)) == ["HOLDOUT_SEALED"]
    p = _cli("--state-dir", os.path.join(APP, "state", "shadow", "x"), "status")
    assert p.returncode == 15 and codes(json.loads(p.stdout)) == ["STATE_UNSAFE"]
    p = _cli("run")
    assert p.returncode == 15


def test_no_network_trading_scheduler_or_llm_imports():
    t = ast.parse(open(os.path.join(APP, "core", "dev_estimate.py"), encoding="utf-8").read())
    names = [a.name for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names] + \
        [n.module or "" for n in ast.walk(t) if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if n.split(".")[0] in ("socket", "requests", "urllib", "urllib3", "http", "ssl",
                                                       "ccxt", "websocket", "websockets", "subprocess", "asyncio",
                                                       "sched", "threading", "anthropic", "openai")]
    p = subprocess.run([sys.executable, "-c", "import json, sys; import core.dev_estimate; "
                        "print(json.dumps(sorted(sys.modules)))"], cwd=APP, capture_output=True, text=True,
                       timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    loaded = json.loads(p.stdout)
    assert not [m for m in loaded if m.startswith(("core.trade_execution", "core.paper_trader", "core.coinex_client",
                                                   "core.history", "core.live_data", "core.venues", "core.safety",
                                                   "core.paper_verify", "core.comparison_verifier"))
                or m.split(".")[0] in ("requests", "urllib3", "ccxt", "websockets", "streamlit")]


def test_nothing_outside_the_tests_imports_the_dev_module():
    hits = []
    for d, dirs, files in os.walk(APP):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            if fn.endswith(".py") and fn != "dev_estimate.py":
                if "dev_estimate" in open(os.path.join(d, fn), encoding="utf-8", errors="replace").read():
                    hits.append(fn)
    assert hits == []


def test_real_runs_and_real_access_stay_disabled_and_app_state_untouched():
    assert DE.REAL_DEV_RUNS is False and PC.REAL_CONFIRMATORY_ACCESS is False
    assert not os.path.exists(os.path.join(APP, "state", "dev_estimate"))
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
