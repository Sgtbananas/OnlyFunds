"""Offline synthetic universe-comparison harness: liquidity-screened 5-10 pairs versus up to 50 (research-only).

**Question it is built for** (the first real-data profitability test, once the gates below are decided): under the
same signal, risk rules, costs and window, does a broad universe (up to 50 pairs) beat a concentrated one (5-10
pairs) net of costs and after allowing for correlated exposure? Here it runs **only on synthetic data**.

**Pipeline, reusing the earlier batches:**
1. **Data (RL1):** a synthetic multi-pair panel. Each pair is one RL1 SYNTHETIC dataset, declared, written as an
   immutable segment and loaded through the RL1 loader with its pinned fingerprint. ``PanelMemberSource`` is an RL1
   ``SyntheticSource`` with a factor model (market, cluster and pair shocks), time-varying quote volume, late
   listings and delistings, so liquidity, correlation and survivorship can be exercised.
2. **Point-in-time screen:** one ranking by trailing median quote volume, computed from bars **before** the window
   start only (listing age, a bar on the last day, the volume threshold), then frozen for the window. Both arms come
   from that one ranking: narrow = the top 5-10, broad = the top up to 50. Delistings are exits, never replaced or
   dropped from the record.
3. **Pre-registration:** a hash-chained register (``comparison/register.jsonl``, RL0's chain scheme) records the
   whole plan (window, screen, arms, pinned datasets, configuration, power plan, decision rule) and both arms as
   trials ``CMP-000001``... before anything runs. A repeated plan needs an explicit ``retest_reason``, and every arm
   ever registered counts in the cumulative trial population.
4. **Jobs (RL0):** one ``SYN_UNIVERSE_ARM`` job per arm, run by the RL0 orchestrator (lock, lease, pause, integrity
   halt, recovery, one attempt per job per cycle).
5. **Statistics (RL2):** ``core.stats.power`` sets the planned minimum held-out length from explicit test parameters;
   ``core.stats.bootstrap`` gives the paired block bootstrap; ``core.stats.multiple`` Holm; ``core.stats.dsr`` the
   deflated Sharpe over the declared arm population and the participation-ratio effective number of positions.

**Held fixed across both arms:** the window, the signal (one-bar momentum, long or flat, decided at the close of
bar t-1 and held over bar t), slot sizing (gross cap / universe size, per-pair cap), the cluster cap and aggregate
beta cap (both can only reduce exposure), the volume-participation cap on buys, the cost model and the starting
capital. Only the universe differs (tested).

**No look-ahead:** every decision for bar t receives a read-only view of bars before t (``Panel.upto``). The screen
receives a view ending before the window. Changing any later bar leaves earlier decisions unchanged (tested).

**Measures:** net simulated P&L, costs by liquidity tier, a 2x cost stress, drawdown, turnover, exposure, cluster
concentration, aggregate beta and the effective number of independent positions; the paired daily difference
broad - net narrow; each arm against its own equal-weight buy and hold and cash.

**Synthetic and ineligible:** every output is research-only and labelled ineligible for profitability claims,
confirmatory evidence and promotion. Costs are simulated and uncalibrated. The decisions this harness leaves
pending (``PENDING_DECISIONS``) are: the venue and cost basis, cost calibration, the confirmatory dataset cutoff,
the public data source, scheduling and promotion.

Command line (manual only; nothing is scheduled, no network):

    python -m core.universe_comparison --state-dir DIR run --world planted --seed 7 --narrow 8 --broad 50 --holdout 730
    python -m core.universe_comparison --state-dir DIR status --plan PLAN_ID
    python -m core.universe_comparison plan-holdout --effect 0.0005 --sd 0.01 --alpha 0.05 --power 0.8 --family-size 3
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.research_engine import datasets as D  # noqa: E402
from core.research_engine import datasource as DS  # noqa: E402
from core.research_engine import orchestrator as O  # noqa: E402
from core.research_engine.jobs import (GENESIS, IntegrityError, OutputExists, canonical, digest_line,  # noqa: E402
                                       held_lock, iso, parse_iso, sha256_bytes, shadow_task, utcnow,
                                       write_once_bytes)
from core.stats import DegenerateInput, StatsInputError  # noqa: E402
from core.stats import bootstrap as SB  # noqa: E402
from core.stats import dsr as SD  # noqa: E402
from core.stats import multiple as SM  # noqa: E402
from core.stats import power as SP  # noqa: E402

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
JOB_KIND = "SYN_UNIVERSE_ARM"
CMP_DIR = "comparison"
REGISTER_FILE = "register.jsonl"
LOCK_FILE = "register.lock"
TRIAL_PREFIX = "CMP-"
PLAN_RE = re.compile(r"^cmp\.[a-z0-9][a-z0-9._-]{0,90}$")
MIN_RETEST_REASON = 10
EXIT_NOT_EVALUATED = 2
WORLDS = ("noise", "planted")
ARMS = ("narrow", "broad")
NARROW_RANGE = (5, 10)
BROAD_MAX = 50

EVIDENCE = ("RESEARCH-ONLY, SYNTHETIC DATA: comparison-harness mechanics only. Ineligible for any profitability or "
            "performance claim, for confirmatory evidence and for promotion. Costs are simulated and uncalibrated.")
COST_STATUS = ("SIMULATED_UNCALIBRATED: synthetic liquidity tiers; no venue is decided (E0 / CF-7), so no fee, "
               "spread or depth figure is calibrated")
PROMOTION = "refused: synthetic comparison results can never be promoted (and D-20 is undecided)"
PENDING_DECISIONS = {
    "venue_and_cost_basis": "E0 / CF-7: no active venue (CoinEx retired); no fee, spread or depth basis",
    "cost_calibration": "CF-7: tiers, impact and participation must be calibrated to the declared venue",
    "confirmatory_dataset_cutoff": "D-24 (CONFIRMATORY_START is None) and D-16 (research data policy)",
    "public_data_source": "D-14 (ext.) / D-21: no public adapter; nothing is fetched",
    "scheduling": "D-17: manual runs only; nothing is scheduled",
    "promotion": "D-20: synthetic results are never promotable",
}

# ------------------------------------------------------------------------------------- declared parameters
PANEL_GENERATOR = "of2.synthetic_panel_member"
PANEL: Dict[str, Any] = {
    "n_pairs": 72, "n_clusters": 6, "interval": "1d",
    "market_sigma": 0.015, "cluster_sigma": 0.01, "idio_sigma_range": [0.012, 0.035],  # liquid .. illiquid
    "market_beta_range": [0.5, 1.5], "cluster_loading_range": [0.5, 1.5],
    "planted_beta": 0.004,  # planted world only: each return gets + planted_beta * sign(previous own return)
    "log_quote_volume_range": [13.0, 19.5], "log_volume_walk_sigma": 0.04, "log_volume_noise_sigma": 0.25,
    "start_price_range": [1.0, 200.0], "spread": 0.004,
    "late_listing_share": 0.2, "late_listing_max_index": 900,
    "delisting_share": 0.1, "delisting_index_range": [300, 1100],
}
CONFIG: Dict[str, Any] = {
    "schema": 1,
    "signal": {"family": "momentum_sign", "lookback": 1, "long_only": True,
               "timing": "decided at the close of bar t-1 from bars before t; held over bar t"},
    "screen": {"volume_lookback_bars": 90, "min_listing_age_bars": 120, "min_median_quote_volume": 1_000_000.0,
               "excluded_symbols": [], "rank_by": "trailing median quote volume (close x volume), bars before the "
                                                 "window only; ties by symbol", "frozen_for_window": True},
    "window": {"warmup_bars": 365},
    "risk": {"gross_cap": 1.0, "max_weight_per_pair": 0.2, "cluster_cap": 0.35, "beta_cap": 0.8,
             "beta_lookback_bars": 90, "beta_min_obs": 30, "max_participation": 0.01, "starting_capital": 250_000.0,
             "sizing": "equal slots: min(max_weight_per_pair, gross_cap / universe size); caps only reduce"},
    "costs": {"status": COST_STATUS, "fee_per_side": 0.001,
              "half_spread_tiers": [[50_000_000.0, 0.0002], [5_000_000.0, 0.0008], [500_000.0, 0.0025], [0.0, 0.006]],
              "impact_coef": 0.02, "impact": "impact_coef * sqrt(trade notional / trailing median quote volume)",
              "delist_exit_multiplier": 3.0, "stress_multiplier": 2.0},
    "baseline": "equal-weight buy and hold of each arm's own universe over the window (entry, delisting and exit "
                "costs), and cash",
    "exposure": {"checkpoint_every_bars": 30, "corr_lookback_bars": 90, "corr_min_rows": 30},
    "test": {"bootstrap": {"block_bars": 20, "n_boot": 2000, "seed": 20261107}, "holm_alpha": 0.05,
             "dsr_bar": 0.95, "family": ["broad_vs_narrow", "broad_vs_baseline", "narrow_vs_baseline"]},
}
# Explicit test parameters for the planned minimum held-out length (synthetic: chosen so a synthetic window is
# feasible; they are not an estimate for real markets).
POWER_SYNTHETIC: Dict[str, Any] = {"effect_per_bar": 0.002, "sd_per_bar": 0.01, "alpha": 0.05, "family_size": 3,
                                   "power": 0.8, "two_sided": True, "variance_inflation": 1.0}
DECISION_RULE = ("Primary: two-sided paired circular block bootstrap of daily net(broad) - net(narrow) on the same "
                 "bars; a difference is labelled only if its Holm-adjusted p <= 0.05 across the 3-test family and "
                 "the 95% interval excludes 0. Secondary: each arm against its equal-weight buy and hold "
                 "(one-sided), with mean net > 0 and primary DSR >= 0.95 over the cumulative arm population. "
                 "Synthetic: labels describe harness mechanics only.")


class ComparisonError(ValueError):
    """A refusal; nothing is registered."""


class PlanInvalid(ComparisonError):
    pass


class Underpowered(ComparisonError):
    pass


class DuplicatePlan(ComparisonError):
    pass


class PlanConflict(ComparisonError):
    pass


class TrialStateError(ComparisonError):
    pass


class PopulationIncomplete(ComparisonError):
    pass


class Rejected(Exception):
    """A deterministic refusal of an arm, written as a REJECTED outcome."""

    def __init__(self, kind: str, reason: str):
        self.kind, self.reason = kind, reason
        super().__init__(f"{kind}: {reason}")


def sha_obj(obj) -> str:
    return sha256_bytes(canonical(obj).encode())


def fsum(a) -> float:
    """Exactly rounded sum. numpy's vectorised sums can differ in the last bit with memory alignment; portfolio
    totals use this so a recomputation reproduces every number bit for bit."""
    return math.fsum(np.asarray(a, dtype=float).ravel().tolist())


# ------------------------------------------------------------------------------------- power plan
def planned_min_holdout(params: Dict[str, Any]) -> Dict[str, Any]:
    """Minimum held-out bars for the primary paired test, from RL2's ``min_sample_size`` with explicit parameters.
    Planning uses alpha / family_size (Holm's first step, the strictest), and sd * sqrt(variance_inflation)."""
    need = {"effect_per_bar", "sd_per_bar", "alpha", "family_size", "power", "two_sided", "variance_inflation"}
    if not isinstance(params, dict) or set(params) != need:
        raise PlanInvalid(f"power parameters must be exactly {sorted(need)}")
    fam = params["family_size"]
    if isinstance(fam, bool) or not isinstance(fam, int) or fam < 1:
        raise PlanInvalid("family_size must be a positive integer")
    infl = params["variance_inflation"]
    if isinstance(infl, bool) or not isinstance(infl, (int, float)) or not math.isfinite(infl) or infl < 1:
        raise PlanInvalid("variance_inflation must be a number >= 1 (dependence only widens the test)")
    if not isinstance(params["two_sided"], bool):
        raise PlanInvalid("two_sided must be true or false")
    alpha_test = params["alpha"] / fam if isinstance(params["alpha"], (int, float)) else params["alpha"]
    sd_eff = params["sd_per_bar"] * math.sqrt(infl) if isinstance(params["sd_per_bar"], (int, float)) else None
    try:
        n = SP.min_sample_size(params["effect_per_bar"], sd_eff, alpha_test, params["power"], params["two_sided"])
    except (StatsInputError, TypeError) as e:
        raise PlanInvalid(f"power parameters refused by core.stats.power: {e}")
    return {"params": dict(params), "alpha_per_test": alpha_test, "sd_effective": sd_eff, "min_holdout_bars": n,
            "method": "core.stats.power.min_sample_size (normal approximation with t correction) for the paired "
                      "mean difference; alpha / family_size; sd * sqrt(variance_inflation)"}


# ------------------------------------------------------------------------------------- synthetic panel (RL1 source)
def panel_hash(panel: Dict[str, Any] = PANEL) -> str:
    return sha_obj(panel)


def panel_members(seed: int, panel: Dict[str, Any] = PANEL) -> List[Dict[str, Any]]:
    """Declared per-pair metadata (cluster, liquidity, listing, delisting). Depends only on the seed and the panel
    parameters, never on the world or the window length."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise PlanInvalid("seed must be a non-negative integer")
    n, k = panel["n_pairs"], panel["n_clusters"]
    u = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 7700]))).random((n, 9))
    q0, q1 = panel["log_quote_volume_range"]
    s0, s1 = panel["idio_sigma_range"]
    b0, b1 = panel["market_beta_range"]
    c0, c1 = panel["cluster_loading_range"]
    p0, p1 = (math.log(x) for x in panel["start_price_range"])
    out = []
    for i in range(n):
        liq = float(u[i, 0])
        listed = 0 if u[i, 5] >= panel["late_listing_share"] else 1 + int(u[i, 6] * panel["late_listing_max_index"])
        delist = None
        if u[i, 7] < panel["delisting_share"]:
            a, b = panel["delisting_index_range"]
            d = a + int(u[i, 8] * (b - a))
            delist = d if d >= listed + 60 else None
        out.append({"index": i, "symbol": f"SYNP{i + 1:03d}", "cluster": i % k, "liquidity": round(liq, 6),
                    "log_quote_volume0": round(q0 + liq * (q1 - q0), 6),
                    "idio_sigma": round(s1 - liq * (s1 - s0), 6),
                    "market_beta": round(b0 + float(u[i, 1]) * (b1 - b0), 6),
                    "cluster_loading": round(c0 + float(u[i, 2]) * (c1 - c0), 6),
                    "start_price": round(math.exp(p0 + float(u[i, 3]) * (p1 - p0)), 4),
                    "list_index": listed, "delist_index": delist})
    return out


def _normals(key: List[int], n: int) -> np.ndarray:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(key))).standard_normal(n)


class PanelMemberSource(DS.SyntheticSource):
    """One synthetic pair of the comparison panel. An RL1 ``SyntheticSource``, so the RL1 store declares, pins and
    loads it with the SYNTHETIC role and its ineligibility labels. Bar ``i`` (local to the listing) depends only on
    the seed, world, panel parameters and the pair's metadata; the market and cluster shocks are shared by all pairs
    of the same seed, so pairs are correlated."""

    def __init__(self, member: Dict[str, Any], seed: int, world: str, panel: Dict[str, Any] = PANEL):
        step = DS.INTERVAL_MS[panel["interval"]]
        super().__init__(member["symbol"], panel["interval"], seed=seed, world=world,
                         start_ms=DS.SYNTHETIC_EPOCH_MS + member["list_index"] * step,
                         start_price=member["start_price"], sigma=member["idio_sigma"], beta=panel["planted_beta"],
                         spread=panel["spread"])
        self.member, self.panel = copy.deepcopy(member), copy.deepcopy(panel)
        self.available = None if member["delist_index"] is None else member["delist_index"] - member["list_index"]

    def descriptor(self) -> Dict[str, Any]:
        return {"kind": self.kind, "generator": PANEL_GENERATOR, "generator_version": 1, "symbol": self.symbol,
                "interval": self.interval, "seed": self.seed, "world": self.world, "start_ms": self.start_ms,
                "member": self.member, "panel": self.panel, "panel_sha256": panel_hash(self.panel)}

    def bars(self, start_index: int, count: int) -> List[Dict[str, Any]]:
        for name, v in (("start_index", start_index), ("count", count)):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise DS.SourceError(f"{name} must be a non-negative integer")
        if count == 0:
            return []
        end = start_index + count
        if self.available is not None and end > self.available:
            raise DS.SourceError(f"{self.symbol} is delisted after {self.available} bars; no later bars exist")
        if end > DS.MAX_BARS:
            raise DS.SourceError(f"at most {DS.MAX_BARS} synthetic bars")
        m, p = self.member, self.panel
        lo, g = m["list_index"], m["list_index"] + end
        mk = _normals([self.seed, 7701], g)[lo:]
        cl = _normals([self.seed, 7702, m["cluster"]], g)[lo:]
        z = _normals([self.seed, 7703, m["index"]], end)
        walk = _normals([self.seed, 7704, m["index"]], end)
        noise = _normals([self.seed, 7705, m["index"]], end)
        u = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, 7706, m["index"]]))).random((end, 2))
        rets = (m["market_beta"] * p["market_sigma"] * mk + m["cluster_loading"] * p["cluster_sigma"] * cl
                + m["idio_sigma"] * z)
        beta = self.params["beta"]  # 0 in the noise world
        if beta:
            out, prev = np.empty(end), 0.0
            for i in range(end):  # causal: only the previous realised return
                out[i] = rets[i] + beta * (1.0 if prev > 0 else -1.0 if prev < 0 else 0.0)
                prev = out[i]
            rets = out
        start = float(m["start_price"])
        close = start * np.exp(np.cumsum(rets))
        open_ = np.concatenate([[start], close[:-1]])
        hi = np.maximum(open_, close) * (1.0 + u[:, 0] * p["spread"])
        lw = np.minimum(open_, close) * (1.0 - u[:, 1] * p["spread"])
        logq = m["log_quote_volume0"] + np.cumsum(p["log_volume_walk_sigma"] * walk) + p["log_volume_noise_sigma"] * noise
        vol = np.exp(logq) / close
        rows = []
        for i in range(start_index, end):
            o, c = round(float(open_[i]), DS.PRICE_DECIMALS), round(float(close[i]), DS.PRICE_DECIMALS)
            rows.append({"created_at": self.open_ms(i), "open": o,
                         "high": max(round(float(hi[i]), DS.PRICE_DECIMALS), o, c),
                         "low": min(round(float(lw[i]), DS.PRICE_DECIMALS), o, c), "close": c,
                         "volume": round(float(vol[i]), DS.PRICE_DECIMALS)})
        return rows


def dataset_id(seed: int, world: str, total_bars: int, symbol: str, panel: Dict[str, Any] = PANEL) -> str:
    return f"synthetic.cmp.p{panel_hash(panel)[:8]}.{world}.s{seed}.n{total_bars}.{symbol.lower()}"


def prepare_panel(root: str, world: str, seed: int, total_bars: int, now=None,
                  panel: Dict[str, Any] = PANEL) -> Dict[str, Dict[str, Any]]:
    """Declare and write every pair listed before ``total_bars`` as an RL1 dataset (idempotent on reruns)."""
    if world not in WORLDS:
        raise PlanInvalid(f"world must be one of {WORLDS}")
    now = now or utcnow()
    store = D.DatasetStore(root)
    pins = {}
    for m in panel_members(seed, panel):
        last = total_bars if m["delist_index"] is None else min(total_bars, m["delist_index"])
        avail = last - m["list_index"]
        if avail <= 0:
            continue  # listed after the whole window: never seen
        src = PanelMemberSource(m, seed, world, panel)
        did = dataset_id(seed, world, total_bars, m["symbol"], panel)
        store.declare(did, src, now=now)
        store.append_segment(did, src, 0, avail, now=now)
        pins[m["symbol"]] = {"dataset_id": did, "fingerprint": store.fingerprint(did)}
    return pins


# ------------------------------------------------------------------------------------- panel and point-in-time views
class PanelView:
    """Read-only bars ``0 .. n - 1`` of a panel. Decisions only ever receive one of these."""

    def __init__(self, panel: "Panel", n: int):
        self.n = n
        self.symbols, self.clusters = panel.symbols, panel.clusters
        self.close, self.qvol = panel.close[:n], panel.qvol[:n]
        self.ret, self.mkt = panel.ret[:n], panel.mkt[:n]


class Panel:
    def __init__(self, symbols: List[str], clusters, close: np.ndarray, qvol: np.ndarray, start_ms: int, step_ms: int):
        self.symbols = list(symbols)
        self.clusters = np.asarray(clusters, dtype=int)
        self.close = np.array(close, dtype=float)
        self.qvol = np.array(qvol, dtype=float)
        self.start_ms, self.step_ms = start_ms, step_ms
        prev = np.vstack([np.full((1, self.close.shape[1]), np.nan), self.close[:-1]])
        with np.errstate(invalid="ignore", divide="ignore"):
            self.ret = self.close / prev - 1.0  # finite only where bars t-1 and t both exist
        self.mkt = np.full(self.close.shape[0], np.nan)  # equal-weight market proxy of the pairs trading at bar g
        for g in range(self.close.shape[0]):
            row = self.ret[g][np.isfinite(self.ret[g])]
            if row.size:
                self.mkt[g] = fsum(row) / row.size
        for a in (self.close, self.qvol, self.ret, self.mkt, self.clusters):
            a.setflags(write=False)

    @property
    def n(self) -> int:
        return self.close.shape[0]

    def upto(self, t: int) -> PanelView:
        if isinstance(t, bool) or not isinstance(t, (int, np.integer)) or not 1 <= t <= self.n:
            raise ValueError(f"a view needs 1 <= t <= {self.n}")
        return PanelView(self, int(t))

    def open_ms(self, g) -> int:
        return self.start_ms + int(g) * self.step_ms


def load_panel(root: str, plan: Dict[str, Any]) -> Panel:
    """Load every pinned pair through the RL1 loader (development purpose, expected fingerprint)."""
    store = D.DatasetStore(root)
    members = {m["symbol"]: m for m in plan["members"]}
    symbols = sorted(plan["datasets"])
    total = plan["window"]["total_bars"]
    step = DS.INTERVAL_MS[plan["panel"]["interval"]]
    close = np.full((total, len(symbols)), np.nan)
    qvol = np.full((total, len(symbols)), np.nan)
    for j, sym in enumerate(symbols):
        pin = plan["datasets"][sym]
        ld = store.load(pin["dataset_id"], "development", expect_fingerprint=pin["fingerprint"])
        if ld.claims_eligible or ld.confirmatory_eligible or not ld.synthetic:
            raise IntegrityError([f"{pin['dataset_id']} is not labelled synthetic and ineligible"])
        g = (ld.frame["created_at"].to_numpy("int64") - DS.SYNTHETIC_EPOCH_MS) // step
        if g.min() < 0 or g.max() >= total:
            raise IntegrityError([f"{pin['dataset_id']} has bars outside the declared window"])
        c = ld.frame["Close"].to_numpy(float)
        close[g, j] = c
        qvol[g, j] = c * ld.frame["Volume"].to_numpy(float)
    return Panel(symbols, [members[s]["cluster"] for s in symbols], close, qvol, DS.SYNTHETIC_EPOCH_MS, step)


# ------------------------------------------------------------------------------------- the point-in-time screen
def screen(view: PanelView, config: Dict[str, Any] = CONFIG) -> Dict[str, Any]:
    """Rank pairs using only the bars in ``view`` (all before the window start)."""
    sc = config["screen"]
    at, lb = view.n, sc["volume_lookback_bars"]
    ranking, excluded = [], {}
    for j, sym in enumerate(view.symbols):
        has = np.isfinite(view.close[:, j])
        if sym in sc["excluded_symbols"]:
            excluded[sym] = "excluded by the declared list"
        elif not has.any():
            excluded[sym] = "not listed before the window"
        elif at - int(np.argmax(has)) < sc["min_listing_age_bars"]:
            excluded[sym] = f"listed {at - int(np.argmax(has))} bars before the window (< {sc['min_listing_age_bars']})"
        elif not has[at - 1]:
            excluded[sym] = "no bar on the last day before the window (delisted)"
        else:
            med = float(np.nanmedian(view.qvol[max(0, at - lb):at, j]))
            if not med >= sc["min_median_quote_volume"]:
                excluded[sym] = f"trailing median quote volume {med:.0f} < {sc['min_median_quote_volume']:.0f}"
            else:
                ranking.append({"symbol": sym, "median_quote_volume": round(med, 2), "cluster": int(view.clusters[j])})
    ranking.sort(key=lambda r: (-r["median_quote_volume"], r["symbol"]))
    return {"at_index": at, "volume_lookback_bars": lb, "ranking": ranking, "excluded": dict(sorted(excluded.items()))}


def check_sizes(narrow: int, broad: int) -> None:
    for name, v in (("narrow", narrow), ("broad", broad)):
        if isinstance(v, bool) or not isinstance(v, int):
            raise PlanInvalid(f"{name} must be an integer")
    if not NARROW_RANGE[0] <= narrow <= NARROW_RANGE[1]:
        raise PlanInvalid(f"the narrow arm must hold {NARROW_RANGE[0]}-{NARROW_RANGE[1]} pairs")
    if not narrow < broad <= BROAD_MAX:
        raise PlanInvalid(f"the broad arm must hold more than the narrow arm and at most {BROAD_MAX} pairs")


def choose_arms(scr: Dict[str, Any], narrow: int, broad: int) -> Dict[str, Any]:
    check_sizes(narrow, broad)
    ranked = [r["symbol"] for r in scr["ranking"]]
    if len(ranked) <= narrow:
        raise PlanInvalid(f"only {len(ranked)} pairs are eligible at the window start; the broad arm must be larger "
                          f"than the narrow arm ({narrow})")
    return {"narrow": {"size": narrow, "symbols": ranked[:narrow]},
            "broad": {"size_requested": broad, "size": min(broad, len(ranked)), "symbols": ranked[:broad]}}


# ------------------------------------------------------------------------------------- decisions and simulation
def half_spread(adv: np.ndarray, tiers) -> np.ndarray:
    out = np.full(adv.shape, float(tiers[-1][1]))
    for thr, hs in reversed(tiers):
        out = np.where(adv >= thr, float(hs), out)
    return out


def _tier_index(adv: np.ndarray, tiers) -> np.ndarray:
    idx = np.full(adv.shape, len(tiers) - 1)
    for k in range(len(tiers) - 1, -1, -1):
        idx = np.where(adv >= tiers[k][0], k, idx)
    return idx


def trailing_median(window: np.ndarray) -> np.ndarray:
    """Per-column median of the finite values; 0 for a column with none (a delisted or unlisted pair)."""
    out = np.zeros(window.shape[1])
    for j in range(window.shape[1]):
        col = window[:, j]
        col = col[np.isfinite(col)]
        if col.size:
            out[j] = float(np.median(col))
    return out


def decide(view: PanelView, members: np.ndarray, active: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
    """Target weights for bar ``view.n`` from bars before it. Identical rules for every arm."""
    t, sig_cfg, risk, sc = view.n, config["signal"], config["risk"], config["screen"]
    lbk = sig_cfg["lookback"]
    r = view.ret[t - lbk:t, members]
    tradable = active & np.isfinite(view.close[t - 1, members])
    signal = tradable & np.isfinite(r).all(0) & (np.nan_to_num(r).sum(0) > 0)
    slot = min(risk["max_weight_per_pair"], risk["gross_cap"] / len(members))
    w = np.where(signal, slot, 0.0)
    clusters = view.clusters[members]
    for k in np.unique(clusters):
        mask = clusters == k
        s = fsum(w[mask])
        if s > risk["cluster_cap"]:
            w[mask] *= risk["cluster_cap"] / s
    b = risk["beta_lookback_bars"]
    rr, mm = view.ret[t - b:t, members], view.mkt[t - b:t, None]
    ok = np.isfinite(rr) & np.isfinite(mm)
    n = ok.sum(0)
    nn = np.maximum(n, 2)
    x, y = np.where(ok, mm, 0.0), np.where(ok, rr, 0.0)
    mx, my = x.sum(0) / np.maximum(n, 1), y.sum(0) / np.maximum(n, 1)
    cov = np.where(ok, (x - mx) * (y - my), 0.0).sum(0) / (nn - 1)
    var = np.where(ok, (x - mx) ** 2, 0.0).sum(0) / (nn - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = np.where((n >= risk["beta_min_obs"]) & (var > 0), cov / np.where(var > 0, var, 1.0), 1.0)
    agg = fsum(w * np.maximum(beta, 0.0))
    if agg > risk["beta_cap"]:
        w *= risk["beta_cap"] / agg
    adv = trailing_median(view.qvol[max(0, t - sc["volume_lookback_bars"]):t, members])
    return {"weights": w, "beta": beta, "adv": adv, "signal": signal}


def _side_cost(trade: np.ndarray, equity: float, adv: np.ndarray, costs: Dict[str, Any]) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        part = np.where(adv > 0, trade * equity / adv, 1.0)
    return costs["fee_per_side"] + half_spread(adv, costs["half_spread_tiers"]) + costs["impact_coef"] * np.sqrt(part)


def _effective_positions(view: PanelView, held: np.ndarray, config: Dict[str, Any]) -> Optional[float]:
    ex = config["exposure"]
    idx = np.flatnonzero(held)
    if idx.size < 2:
        return float(idx.size)
    rr = view.ret[view.n - ex["corr_lookback_bars"]:view.n][:, idx]
    rr = rr[np.isfinite(rr).all(1)]
    if rr.shape[0] < ex["corr_min_rows"] or np.any(np.std(rr, 0) == 0):
        return None
    return SD.effective_trials_participation_ratio(np.corrcoef(rr.T))


def simulate_arm(panel: Panel, symbols: List[str], start: int, end: int, config: Dict[str, Any] = CONFIG,
                 cost_multiplier: float = 1.0, record_weights: bool = False) -> Dict[str, Any]:
    """Simulate one arm over bars ``start .. end - 1``; it starts flat and ends flat."""
    if not 1 <= start < end <= panel.n:
        raise Rejected("INVALID_WINDOW", f"window {start}..{end} is not inside the panel (0..{panel.n})")
    members = np.array([panel.symbols.index(s) for s in symbols])
    risk, costs = config["risk"], config["costs"]
    tiers = costs["half_spread_tiers"]
    m = len(members)
    h = np.zeros(m)
    active = np.ones(m, dtype=bool)
    equity = float(risk["starting_capital"])
    rows = {k: [] for k in ("net", "gross", "cost", "exposure", "positions", "max_cluster", "agg_beta", "turnover")}
    tier_cost = np.zeros(len(tiers))
    weights = [] if record_weights else None
    eff, forced_exits, clipped = [], 0, 0
    clusters = panel.clusters[members]
    for t in range(start, end):
        view = panel.upto(t)
        d = decide(view, members, active, config)
        w, adv = d["weights"].copy(), d["adv"]
        gone = active & ~np.isfinite(panel.close[t, members])  # delisted: exit at the last close, never re-entered
        w[gone] = 0.0
        active &= ~gone
        buy = w - h
        cap = np.where(adv > 0, risk["max_participation"] * adv / equity, 0.0)
        limit = (buy > cap) & ~gone
        clipped += int(limit.sum())
        w = np.where(limit, h + cap, w)
        trade = np.abs(w - h)
        side = _side_cost(trade, equity, adv, costs)
        side = np.where(gone, side * costs["delist_exit_multiplier"], side)
        per = trade * side * cost_multiplier
        r = np.where(w > 0, np.nan_to_num(panel.ret[t, members]), 0.0)
        gross = fsum(w * r)
        c = fsum(per)
        drift = w * (1.0 + r)
        if t == end - 1:  # close out at the end of the window
            hx = drift / max(1.0 + gross - c, 1e-12)
            per_x = hx * _side_cost(hx, equity, adv, costs) * cost_multiplier
            c += fsum(per_x)
            np.add.at(tier_cost, _tier_index(adv, tiers), per_x)
        net = gross - c
        np.add.at(tier_cost, _tier_index(adv, tiers), per)
        forced_exits += int((gone & (h > 0)).sum())
        if (t - start) % config["exposure"]["checkpoint_every_bars"] == 0:
            held = np.zeros(len(panel.symbols), dtype=bool)  # w is arm-local; the view's columns are the panel's
            held[members[w > 0]] = True
            e = _effective_positions(view, held, config)
            if e is not None:
                eff.append(e)
        csum = [fsum(w[clusters == k]) for k in np.unique(clusters)]
        rows["net"].append(net)
        rows["gross"].append(gross)
        rows["cost"].append(c)
        rows["exposure"].append(fsum(w))
        rows["positions"].append(int((w > 0).sum()))
        rows["max_cluster"].append(max(csum) if csum else 0.0)
        rows["agg_beta"].append(fsum(w * np.maximum(d["beta"], 0.0)))
        rows["turnover"].append(fsum(trade))
        if record_weights:
            weights.append(w.tolist())
        equity *= 1.0 + net
        h = drift / max(1.0 + net, 1e-12)
    out = {k: np.array(v, dtype=float) for k, v in rows.items()}
    out.update(tier_cost=tier_cost, effective_positions=eff, forced_exits=forced_exits, participation_clips=clipped,
               final_equity=equity, members=list(symbols))
    if record_weights:
        out["weights"] = np.array(weights)
    return out


def buy_and_hold(panel: Panel, symbols: List[str], start: int, end: int, config: Dict[str, Any] = CONFIG,
                 cost_multiplier: float = 1.0) -> np.ndarray:
    """Equal-weight buy and hold of the arm's universe: entry at the window start, delisting exits, final exit."""
    members = np.array([panel.symbols.index(s) for s in symbols])
    costs = config["costs"]
    equity = float(config["risk"]["starting_capital"])
    h = np.zeros(len(members))
    active = np.ones(len(members), dtype=bool)
    out = []
    for t in range(start, end):
        view = panel.upto(t)
        adv = trailing_median(view.qvol[max(0, t - config["screen"]["volume_lookback_bars"]):t, members])
        w = np.full(len(members), 1.0 / len(members)) if t == start else h.copy()
        gone = active & ~np.isfinite(panel.close[t, members])
        w[gone] = 0.0
        active &= ~gone
        trade = np.abs(w - h)
        side = np.where(gone, _side_cost(trade, equity, adv, costs) * costs["delist_exit_multiplier"],
                        _side_cost(trade, equity, adv, costs))
        c = fsum(trade * side) * cost_multiplier
        r = np.where(w > 0, np.nan_to_num(panel.ret[t, members]), 0.0)
        gross = fsum(w * r)
        drift = w * (1.0 + r)
        if t == end - 1:
            hx = drift / max(1.0 + gross - c, 1e-12)
            c += fsum(hx * _side_cost(hx, equity, adv, costs)) * cost_multiplier
        net = gross - c
        out.append(net)
        equity *= 1.0 + net
        h = drift / max(1.0 + net, 1e-12)
    return np.array(out)


def max_drawdown(net: np.ndarray) -> float:
    eq = np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(net, dtype=float))])
    return float(np.max(1.0 - eq / np.maximum.accumulate(eq)))


def arm_metrics(sim: Dict[str, Any], baseline: np.ndarray, stress: Dict[str, Any], config: Dict[str, Any]) -> Dict:
    net = sim["net"]
    try:
        mo = SD.sharpe_moments(net)
        moments = {"n_obs": mo.n_obs, "sharpe": mo.sharpe, "skew": mo.skew, "kurtosis": mo.kurtosis}
    except DegenerateInput:
        moments = None
    tiers = config["costs"]["half_spread_tiers"]
    eff = sim["effective_positions"]
    return {"n_bars": int(net.size), "total_net_return": float(np.prod(1.0 + net) - 1.0),
            "mean_net": float(net.mean()), "sd_net": float(net.std(ddof=1)), "moments": moments,
            "sharpe_per_bar": None if moments is None else moments["sharpe"],
            "max_drawdown": max_drawdown(net), "total_cost": fsum(sim["cost"]),
            "cost_by_tier": {f">= {t[0]:.0f}": float(c) for t, c in zip(tiers, sim["tier_cost"])},
            "mean_turnover": float(sim["turnover"].mean()), "mean_exposure": float(sim["exposure"].mean()),
            "mean_positions": float(sim["positions"].mean()), "max_cluster_weight": float(sim["max_cluster"].max()),
            "mean_aggregate_beta": float(sim["agg_beta"].mean()), "max_aggregate_beta": float(sim["agg_beta"].max()),
            "effective_positions_mean": float(np.mean(eff)) if eff else None,
            "effective_positions_min": float(np.min(eff)) if eff else None,
            "forced_delisting_exits": sim["forced_exits"], "participation_clips": sim["participation_clips"],
            "baseline_total_return": float(np.prod(1.0 + baseline) - 1.0), "baseline_mean": float(baseline.mean()),
            "stress_mean_net": float(stress["net"].mean()),
            "stress_total_net_return": float(np.prod(1.0 + stress["net"]) - 1.0)}


# ------------------------------------------------------------------------------------- the comparison register
class ComparisonRegister:
    """Append-only, hash-chained plan register (RL0's chain scheme). Plans and both arms are recorded before any
    arm runs; nothing is ever rewritten."""

    def __init__(self, root: str, lock_timeout: float = 30.0):
        self.root = os.path.abspath(root)
        self.dir = os.path.join(self.root, CMP_DIR)
        self.path = os.path.join(self.dir, REGISTER_FILE)
        self.lock_path = os.path.join(self.dir, LOCK_FILE)
        self.lock_timeout = lock_timeout

    def _read(self):
        if not os.path.exists(self.path):
            return [], GENESIS
        with open(self.path, "rb") as f:
            lines = f.read().decode("utf-8").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        events, prev = [], GENESIS
        for i, line in enumerate(lines):
            try:
                e = json.loads(line)
            except ValueError:
                raise IntegrityError([f"{REGISTER_FILE} line {i + 1}: unreadable"])
            if e.get("prev_sha256") != prev or e.get("seq") != i:
                raise IntegrityError([f"{REGISTER_FILE} line {i + 1}: chain broken"])
            prev = digest_line(line)
            events.append(e)
        return events, prev

    @staticmethod
    def _replay(events):
        plans, trials, by_hash = {}, {}, {}
        for e in events:
            typ = e.get("type")
            if typ == "PLAN_REGISTERED":
                if e["plan_id"] in plans or sha_obj(e["plan"]) != e["content_hash"]:
                    raise IntegrityError([f"plan {e['plan_id']}: duplicate or altered registration"])
                plans[e["plan_id"]] = {"plan_id": e["plan_id"], "content_hash": e["content_hash"], "plan": e["plan"],
                                       "trial_ids": e["trial_ids"], "retest_of": e.get("retest_of"),
                                       "retest_reason": e.get("retest_reason"), "registered_at": e["time"]}
                by_hash.setdefault(e["content_hash"], e["plan_id"])
                for arm, tid in e["trial_ids"].items():
                    trials[tid] = {"trial_id": tid, "plan_id": e["plan_id"], "arm": arm, "registered_at": e["time"],
                                   "started_at": None, "result": None}
            elif typ == "ARM_STARTED":
                tr = trials.get(e.get("trial_id"))
                if tr is None or tr["started_at"] is not None:
                    raise IntegrityError([f"ARM_STARTED for {e.get('trial_id')} is not valid"])
                tr["started_at"] = e["time"]
            elif typ == "ARM_RESULT":
                tr = trials.get(e.get("trial_id"))
                if tr is None or tr["started_at"] is None or tr["result"] is not None:
                    raise IntegrityError([f"ARM_RESULT for {e.get('trial_id')} is not valid"])
                tr["result"] = e["result"]
            else:
                raise IntegrityError([f"unknown register event {typ!r}"])
        return plans, trials, by_hash

    def state(self) -> Dict[str, Any]:
        events, head = self._read()
        plans, trials, by_hash = self._replay(events)
        return {"plans": plans, "trials": trials, "by_hash": by_hash, "chain_head": head, "events": len(events)}

    def _append(self, now, head, start_seq, new) -> None:
        lines, prev = [], head
        for k, e in enumerate(new):
            line = canonical(dict(e, seq=start_seq + k, time=iso(now), prev_sha256=prev))
            prev = digest_line(line)
            lines.append(line)
        with open(self.path, "ab") as f:
            f.write(("\n".join(lines) + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())

    def register_plan(self, plan_id: str, plan: Dict[str, Any], now=None,
                      retest_reason: Optional[str] = None) -> Dict[str, Any]:
        now = now or utcnow()
        if not isinstance(plan_id, str) or not PLAN_RE.match(plan_id):
            raise PlanInvalid("plan ids must match 'cmp.<lower-case letters, digits, . _ ->'")
        canonical(plan)
        content = sha_obj(plan)
        if retest_reason is not None:
            if not isinstance(retest_reason, str) or len(" ".join(retest_reason.split())) < MIN_RETEST_REASON:
                raise PlanInvalid(f"retest_reason must explain the retest (at least {MIN_RETEST_REASON} characters)")
            retest_reason = " ".join(retest_reason.split())
        os.makedirs(self.dir, exist_ok=True)
        with held_lock(self.lock_path, self.lock_timeout):
            events, head = self._read()
            plans, trials, by_hash = self._replay(events)
            if plan_id in plans:
                if plans[plan_id]["content_hash"] != content:
                    raise PlanConflict(f"plan {plan_id} is already registered with different content; it is never "
                                       "overwritten")
                return copy.deepcopy(plans[plan_id])
            if content in by_hash and retest_reason is None:
                raise DuplicatePlan(f"the same plan is already registered as {by_hash[content]}; a retest needs an "
                                    "explicit retest_reason; nothing was registered")
            if content not in by_hash and retest_reason is not None:
                raise PlanInvalid("retest_reason was given for a plan that has never been registered")
            ids = {arm: f"{TRIAL_PREFIX}{len(trials) + i + 1:06d}" for i, arm in enumerate(ARMS)}
            self._append(now, head, len(events), [{
                "type": "PLAN_REGISTERED", "plan_id": plan_id, "content_hash": content, "plan": plan,
                "trial_ids": ids, "retest_of": by_hash.get(content), "retest_reason": retest_reason,
                "evidence": EVIDENCE, "confirmatory_eligible": False, "claims_eligible": False}])
        return copy.deepcopy(self.state()["plans"][plan_id])

    def start_arm(self, trial_id: str, now=None) -> Dict[str, Any]:
        now = now or utcnow()
        with held_lock(self.lock_path, self.lock_timeout):
            events, head = self._read()
            _, trials, _ = self._replay(events)
            tr = trials.get(trial_id)
            if tr is None:
                raise TrialStateError(f"{trial_id} is not registered; arms are registered before execution")
            if tr["result"] is not None:
                raise TrialStateError(f"{trial_id} already has a result")
            reg = parse_iso(tr["registered_at"])
            if reg is None or now < reg:
                raise TrialStateError(f"{trial_id}: execution time {iso(now)} is before its registration")
            if tr["started_at"] is None:
                self._append(now, head, len(events), [{"type": "ARM_STARTED", "trial_id": trial_id}])
        return copy.deepcopy(self.state()["trials"][trial_id])

    def record_arm(self, trial_id: str, sharpe: float, n_obs: int, outcome_sha256: str, now=None) -> Dict[str, Any]:
        now = now or utcnow()
        if isinstance(sharpe, bool) or not isinstance(sharpe, (int, float)) or not math.isfinite(sharpe):
            raise TrialStateError("sharpe must be a finite number (per bar)")
        with held_lock(self.lock_path, self.lock_timeout):
            events, head = self._read()
            _, trials, _ = self._replay(events)
            tr = trials.get(trial_id)
            if tr is None or tr["started_at"] is None:
                raise TrialStateError(f"{trial_id} was not started")
            if tr["result"] is not None:
                raise TrialStateError(f"{trial_id} already has a result; results are never replaced")
            self._append(now, head, len(events), [{"type": "ARM_RESULT", "trial_id": trial_id, "result": {
                "sharpe_per_bar": float(sharpe), "n_obs": int(n_obs), "outcome_sha256": outcome_sha256,
                "evidence": EVIDENCE, "confirmatory_eligible": False, "claims_eligible": False}}])
        return copy.deepcopy(self.state()["trials"][trial_id])

    def population_kwargs(self, name: str) -> Dict[str, Any]:
        s = self.state()
        trials = s["trials"]
        missing = sorted(t for t, tr in trials.items() if tr["result"] is None)
        if missing:
            raise PopulationIncomplete(f"{len(missing)} registered arm(s) have no result ({missing[:4]}); every "
                                       "registered arm counts, so none can be left out")
        steps = {DS.INTERVAL_MS[p["plan"]["panel"]["interval"]] for p in s["plans"].values()}
        if len(steps) != 1:
            raise PopulationIncomplete("arms use different bar intervals; one population needs one periodicity")
        return {"name": name, "sharpe_by_trial": {t: trials[t]["result"]["sharpe_per_bar"] for t in sorted(trials)},
                "declared_n": len(trials), "periods_per_year": 365 * 86_400_000 / steps.pop(),
                "source": (f"comparison register {REGISTER_FILE}: {len(trials)} arms from {len(s['plans'])} plan(s), "
                           f"retests included, chain head {s['chain_head'][:16]}; synthetic, not evidence")}


# ------------------------------------------------------------------------------------- planning
def plan_id_for(world: str, seed: int, narrow: int, broad: int, holdout: int, config=CONFIG, power=POWER_SYNTHETIC):
    return (f"cmp.{world}.s{seed}.k{narrow}v{broad}.h{holdout}."
            f"{sha_obj({'config': config, 'power': power, 'panel': PANEL})[:10]}")


def build_plan(root: str, world: str, seed: int, narrow: int, broad: int, holdout: int, now=None,
               config: Dict[str, Any] = CONFIG, power: Dict[str, Any] = POWER_SYNTHETIC):
    """Validate, check power, write the synthetic panel (RL1) and return (plan_id, plan). Registers nothing."""
    if world not in WORLDS:
        raise PlanInvalid(f"world must be one of {WORLDS}")
    if isinstance(holdout, bool) or not isinstance(holdout, int) or holdout < 2:
        raise PlanInvalid("holdout must be an integer number of bars")
    check_sizes(narrow, broad)
    pw = planned_min_holdout(power)
    if holdout < pw["min_holdout_bars"]:
        raise Underpowered(f"declared holdout {holdout} bars is below the planned minimum {pw['min_holdout_bars']} "
                           f"from the power parameters {power}; nothing was written")
    warm = config["window"]["warmup_bars"]
    total = warm + holdout
    pins = prepare_panel(root, world, seed, total, now=now)
    members = [m for m in panel_members(seed) if m["symbol"] in pins]
    plan_stub = {"members": members, "datasets": pins, "window": {"total_bars": total}, "panel": PANEL}
    panel = load_panel(root, plan_stub)
    scr = screen(panel.upto(warm), config)
    arms = choose_arms(scr, narrow, broad)
    plan = {"schema": 1, "kind": "synthetic_universe_comparison_plan", "world": world, "seed": seed,
            "window": {"warmup_bars": warm, "start_index": warm, "end_index": total, "holdout_bars": holdout,
                       "total_bars": total, "start_ms": panel.open_ms(warm), "end_ms": panel.open_ms(total - 1)},
            "panel": PANEL, "panel_sha256": panel_hash(), "members": members, "datasets": pins,
            "config": config, "config_sha256": sha_obj(config), "power": pw, "screen": scr, "arms": arms,
            "decision_rule": DECISION_RULE, "evidence": EVIDENCE, "research_only": True, "synthetic": True,
            "eligible_for_profitability_claims": False, "eligible_for_promotion": False,
            "confirmatory_eligible": False, "pending_decisions": PENDING_DECISIONS}
    return plan_id_for(world, seed, narrow, broad, holdout, config, power), plan


# ------------------------------------------------------------------------------------- arm outcomes (RL0 handler)
def _plan_dir(root: str, plan_id: str) -> str:
    return os.path.join(root, CMP_DIR, plan_id)


def _outcome_path(root: str, plan_id: str, trial_id: str) -> str:
    return os.path.join(_plan_dir(root, plan_id), f"{trial_id}.outcome.json")


def _seal(body: Dict[str, Any]) -> bytes:
    return (canonical(dict(body, outcome_sha256=sha_obj(body))) + "\n").encode()


def read_outcome(path: str, trial_id: str) -> Dict[str, Any]:
    try:
        rec = json.loads(open(path, "rb").read().decode("utf-8"))
        body = {k: v for k, v in rec.items() if k != "outcome_sha256"}
        ok = rec.get("trial_id") == trial_id and rec.get("outcome_sha256") == sha_obj(body)
        if ok and rec.get("status") == "ACCEPTED":
            ok = rec["series_sha256"] == sha_obj(rec["series"])
    except (OSError, ValueError, KeyError, TypeError):
        ok = False
    if not ok:
        raise IntegrityError([f"comparison outcome for {trial_id} is not valid"])
    return rec


def run_arm(panel: Panel, plan: Dict[str, Any], arm: str) -> Dict[str, Any]:
    cfg, win = plan["config"], plan["window"]
    if screen(panel.upto(win["start_index"]), cfg) != plan["screen"]:
        raise Rejected("SCREEN_MISMATCH", "the point-in-time screen no longer reproduces the registered ranking")
    syms = plan["arms"][arm]["symbols"]
    sim = simulate_arm(panel, syms, win["start_index"], win["end_index"], cfg)
    stress = simulate_arm(panel, syms, win["start_index"], win["end_index"], cfg,
                          cost_multiplier=cfg["costs"]["stress_multiplier"])
    base = buy_and_hold(panel, syms, win["start_index"], win["end_index"], cfg)
    if not np.std(sim["net"]) > 0:
        raise Rejected("NO_EXPOSURE", "the arm never held a position in the window; no return moments exist")
    series = {"open_ms": [panel.open_ms(g) for g in range(win["start_index"], win["end_index"])],
              "net": sim["net"].tolist(), "gross": sim["gross"].tolist(), "cost": sim["cost"].tolist(),
              "net_stress": stress["net"].tolist(), "baseline": base.tolist(),
              "exposure": sim["exposure"].tolist(), "max_cluster": sim["max_cluster"].tolist(),
              "agg_beta": sim["agg_beta"].tolist()}
    return {"status": "ACCEPTED", "metrics": arm_metrics(sim, base, stress, cfg), "series": series,
            "series_sha256": sha_obj(series)}


def make_handler(root: str):
    """RL0 handler for ``SYN_UNIVERSE_ARM`` jobs (params: trial_id). A retried job reuses the written outcome and
    never records a second result."""
    def handler(ctx):
        tid = ctx.params["trial_id"]
        reg = ComparisonRegister(root)
        st = reg.state()
        tr = st["trials"].get(tid)
        if tr is None:
            raise IntegrityError([f"job for unregistered arm {tid}"])
        plan = st["plans"][tr["plan_id"]]["plan"]
        path = _outcome_path(root, tr["plan_id"], tid)
        if os.path.lexists(path):
            out = read_outcome(path, tid)
        else:
            reg.start_arm(tid, now=ctx.now())
            body = {"schema": 1, "kind": "synthetic_universe_arm_outcome", "trial_id": tid, "plan_id": tr["plan_id"],
                    "arm": tr["arm"], "plan_content_sha256": st["plans"][tr["plan_id"]]["content_hash"],
                    "config_sha256": plan["config_sha256"], "research_only": True, "synthetic": True,
                    "evidence": EVIDENCE, "cost_model": COST_STATUS, "eligible_for_profitability_claims": False,
                    "eligible_for_promotion": False, "confirmatory_eligible": False}
            try:
                result = run_arm(load_panel(root, plan), plan, tr["arm"])
            except D.DatasetError as e:
                result = {"status": "REJECTED", "rejection": {"kind": e.__class__.__name__, "reason": str(e)[:500]}}
            except Rejected as e:
                result = {"status": "REJECTED", "rejection": {"kind": e.kind, "reason": e.reason[:500]}}
            os.makedirs(os.path.dirname(path), exist_ok=True)
            try:
                write_once_bytes(path, _seal(dict(body, **result)))
            except OutputExists:
                pass
            out = read_outcome(path, tid)
        if out["status"] == "ACCEPTED":
            tr = reg.state()["trials"][tid]
            if tr["result"] is None:
                mo = out["metrics"]["moments"]
                if mo is None:
                    raise IntegrityError([f"{tid}: accepted outcome without return moments"])
                reg.record_arm(tid, mo["sharpe"], mo["n_obs"], out["outcome_sha256"], now=ctx.now())
            elif tr["result"]["outcome_sha256"] != out["outcome_sha256"]:
                raise IntegrityError([f"{tid}: recorded result does not match the written outcome"])
        return {"trial_id": tid, "status": out["status"], "outcome_sha256": out["outcome_sha256"]}
    return handler


# ------------------------------------------------------------------------------------- paired evaluation
def _boot(values: np.ndarray, b: Dict[str, Any]):
    return SB.circular_block_bootstrap_mean(values, b["block_bars"], b["n_boot"], b["seed"])


def _row(bt) -> Dict[str, float]:
    return {"mean": bt.estimate, "ci_low": bt.ci_low, "ci_high": bt.ci_high, "p_one_sided_le_0": bt.p_one_sided_le_0}


def evaluate_plan(root: str, plan_id: str) -> Dict[str, Any]:
    """Write the paired comparison once both arms have outcomes. Returns its status (and path when written)."""
    d = _plan_dir(root, plan_id)
    path = os.path.join(d, "evaluation.json")
    if os.path.lexists(path):
        return {"status": "EXISTS", "path": path, "evaluation": json.loads(open(path, encoding="utf-8").read())}
    reg = ComparisonRegister(root)
    st = reg.state()
    if plan_id not in st["plans"]:
        return {"status": "NO_SUCH_PLAN"}
    entry = st["plans"][plan_id]
    plan, ids = entry["plan"], entry["trial_ids"]
    cfg, test = plan["config"], plan["config"]["test"]
    outcomes = {}
    for arm in ARMS:
        p = _outcome_path(root, plan_id, ids[arm])
        if not os.path.lexists(p):
            return {"status": "PENDING", "missing": ids[arm]}
        outcomes[arm] = read_outcome(p, ids[arm])
    ev: Dict[str, Any] = {"schema": 1, "kind": "synthetic_universe_comparison", "plan_id": plan_id,
                          "plan_content_sha256": entry["content_hash"], "trial_ids": ids, "world": plan["world"],
                          "research_only": True, "synthetic": True, "evidence": EVIDENCE, "cost_model": COST_STATUS,
                          "eligible_for_profitability_claims": False, "eligible_for_promotion": False,
                          "confirmatory_eligible": False, "promotion": PROMOTION,
                          "pending_decisions": PENDING_DECISIONS, "power": plan["power"],
                          "arms": {a: {"size": len(plan["arms"][a]["symbols"]), "symbols": plan["arms"][a]["symbols"]}
                                   for a in ARMS}}
    rejected = {a: o["rejection"] for a, o in outcomes.items() if o["status"] != "ACCEPTED"}
    if rejected:
        ev.update(status="INCOMPLETE_REJECTED_ARMS", rejected=rejected,
                  note="no comparison is computed while an arm was rejected; register a new plan")
    else:
        sn, sb = outcomes["narrow"]["series"], outcomes["broad"]["series"]
        if sn["open_ms"] != sb["open_ms"]:
            raise IntegrityError([f"{plan_id}: the arms were not simulated on the same bars"])
        try:
            kw = reg.population_kwargs("synthetic universe-comparison cumulative arm population")
        except PopulationIncomplete as e:
            return {"status": "PENDING_POPULATION", "reason": str(e)}
        pop = SD.TrialPopulation(**kw)
        b = test["bootstrap"]
        diff = np.array(sb["net"]) - np.array(sn["net"])
        up, down = _boot(diff, b), _boot(-diff, b)
        p_two = min(1.0, 2.0 * min(up.p_one_sided_le_0, down.p_one_sided_le_0))
        stress = _boot(np.array(sb["net_stress"]) - np.array(sn["net_stress"]), b)
        vs_base, pvals = {}, {"broad_vs_narrow": p_two}
        for arm in ARMS:
            s = outcomes[arm]["series"]
            bt = _boot(np.array(s["net"]) - np.array(s["baseline"]), b)
            vs_base[arm] = _row(bt)
            pvals[f"{arm}_vs_baseline"] = bt.p_one_sided_le_0
        holm = SM.holm_decisions(f"universe comparison {plan_id}", pvals, test["holm_alpha"])
        arms_out = {}
        for arm in ARMS:
            o = outcomes[arm]
            mo = o["metrics"]["moments"]
            r = SD.deflated_sharpe(pop, ids[arm], SD.SharpeMoments(mo["n_obs"], mo["sharpe"], mo["skew"],
                                                                   mo["kurtosis"]))
            key = f"{arm}_vs_baseline"
            reasons = []
            if not holm.rejected[key]:
                reasons.append(f"Holm-adjusted p {holm.adjusted[key]:.4f} > {test['holm_alpha']}")
            if vs_base[arm]["ci_low"] <= 0:
                reasons.append("bootstrap lower bound of mean(arm - buy and hold) <= 0")
            if r.dsr < test["dsr_bar"]:
                reasons.append(f"primary DSR {r.dsr:.3f} < {test['dsr_bar']}")
            if o["metrics"]["mean_net"] <= 0:
                reasons.append("mean net return <= 0")
            arms_out[arm] = {"trial_id": ids[arm], "metrics": o["metrics"], "vs_baseline": vs_base[arm],
                             "holm_adjusted_p": holm.adjusted[key],
                             "dsr": {"dsr": r.dsr, "z": r.z, "sr0": r.sr0, "sharpe": r.sharpe, "n_trials": r.n_trials},
                             "label": "SYNTHETIC_ARM_BEATS_BASELINE" if not reasons else "NO_SYNTHETIC_EDGE_VS_BASELINE",
                             "reasons": reasons or ["all predeclared checks met on synthetic data"],
                             "outcome_sha256": o["outcome_sha256"]}
        detected = holm.rejected["broad_vs_narrow"] and (up.ci_low > 0 or up.ci_high < 0)
        label = ("NO_SYNTHETIC_DIFFERENCE" if not detected else
                 "SYNTHETIC_DIFFERENCE_BROAD_AHEAD" if up.estimate > 0 else "SYNTHETIC_DIFFERENCE_NARROW_AHEAD")
        sd_obs = float(np.std(diff, ddof=1))
        pp = plan["power"]
        achieved = (SP.power_of_mean_test(int(diff.size), pp["params"]["effect_per_bar"], sd_obs,
                                          pp["alpha_per_test"], pp["params"]["two_sided"]) if sd_obs > 0 else None)
        ev.update(status="EVALUATED", label=label, arms_detail=arms_out,
                  paired={"definition": "daily net(broad) - net(narrow), same bars, same rules",
                          "n_bars": int(diff.size), **_row(up), "p_two_sided": p_two,
                          "holm_adjusted_p": holm.adjusted["broad_vs_narrow"], "sd_per_bar": sd_obs,
                          "achieved_power_at_planned_effect": achieved,
                          "stress_2x_costs": _row(stress)},
                  holm={"family": holm.family, "alpha": holm.alpha, "family_size": holm.family_size,
                        "adjusted": holm.adjusted},
                  population={"name": pop.name, "n_trials": pop.n, "fingerprint": pop.fingerprint,
                              "source": pop.source})
    data = (json.dumps(json.loads(canonical(ev)), indent=1, sort_keys=True) + "\n").encode()
    os.makedirs(d, exist_ok=True)
    try:
        write_once_bytes(path, data)
        write_once_bytes(os.path.join(d, "evaluation.md"), _markdown(ev).encode("utf-8"))
    except OutputExists:
        return {"status": "EXISTS", "path": path, "evaluation": json.loads(open(path, encoding="utf-8").read())}
    return {"status": ev["status"], "path": path, "evaluation": ev}


def _markdown(ev: Dict[str, Any]) -> str:
    lines = [f"# Synthetic universe comparison: {ev['plan_id']}", "", f"**{ev['evidence']}**", "",
             f"Cost model: {ev['cost_model']}.", "", f"Status: {ev['status']}.", ""]
    if ev["status"] == "EVALUATED":
        p = ev["paired"]
        lines += [f"**Label:** {ev['label']} (synthetic mechanics only).", "",
                  f"Paired daily difference broad - narrow over {p['n_bars']} bars: mean {p['mean']:.6f}, 95% "
                  f"interval {p['ci_low']:.6f} to {p['ci_high']:.6f}, two-sided p {p['p_two_sided']:.4f}, Holm "
                  f"{p['holm_adjusted_p']:.4f}. With 2x costs: mean {p['stress_2x_costs']['mean']:.6f}.", "",
                  "| Arm | Pairs | Net return | Max drawdown | Costs | Eff. positions | Max cluster | Label |",
                  "|---|---|---|---|---|---|---|---|"]
        for arm, r in ev["arms_detail"].items():
            m = r["metrics"]
            eff = "n/a" if m["effective_positions_mean"] is None else f"{m['effective_positions_mean']:.1f}"
            lines.append(f"| {arm} | {ev['arms'][arm]['size']} | {m['total_net_return']:.4f} | "
                         f"{m['max_drawdown']:.4f} | {m['total_cost']:.4f} | {eff} | {m['max_cluster_weight']:.3f} | "
                         f"{r['label']} |")
        lines += ["", f"Planned minimum held-out length: {ev['power']['min_holdout_bars']} bars "
                      f"(explicit parameters {ev['power']['params']})."]
    else:
        lines += ["Rejected arms:", ""] + [f"- {a}: {r['kind']}: {r['reason']}" for a, r in ev["rejected"].items()]
    lines += ["", "Pending decisions: " + "; ".join(f"{k}: {v}" for k, v in ev["pending_decisions"].items()), "",
              f"Promotion: {ev['promotion']}."]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------- the run
def _inside_app_state(root: str) -> bool:
    real = os.path.normcase(os.path.join(APP_DIR, "state"))
    r = os.path.normcase(os.path.abspath(root))
    return r == real or r.startswith(real + os.sep)


def run(root: str, world: str = "planted", seed: int = 7, narrow: int = 8, broad: int = 50, holdout: int = 730,
        now_fn=None, config: Dict[str, Any] = CONFIG, power: Dict[str, Any] = POWER_SYNTHETIC) -> Dict[str, Any]:
    """Plan, register, simulate both arms as RL0 jobs and evaluate. Fails closed; exit 0 only when evaluated."""
    root = os.path.abspath(root)
    now_fn = now_fn or utcnow
    out: Dict[str, Any] = {"command": "run", "state_dir": root, "research_only": True, "synthetic": True,
                           "evidence": EVIDENCE, "promotion": PROMOTION, "pending_decisions": PENDING_DECISIONS,
                           "exit_code": O.EXIT_REFUSED}
    if _inside_app_state(root):
        return dict(out, status="REFUSED", reason="the comparison needs an isolated state folder outside the app's "
                                                  "state/")
    if O.halt_state(root) is not None:
        return dict(out, status="REFUSED_HALTED", exit_code=O.EXIT_HALTED, reason="integrity halt active; nothing done")
    if O.pause_state(root) is not None:
        return dict(out, status="REFUSED_PAUSED", exit_code=O.EXIT_PAUSED, reason="paused; nothing done")
    try:
        plan_id, plan = build_plan(root, world, seed, narrow, broad, holdout, now=now_fn(), config=config, power=power)
        entry = ComparisonRegister(root).register_plan(plan_id, plan, now=now_fn())
    except ComparisonError as e:
        return dict(out, status="REFUSED_" + e.__class__.__name__.upper(), reason=str(e))
    except D.DatasetError as e:
        return dict(out, status="REFUSED_DATA", reason=f"{e.__class__.__name__}: {e}")
    except IntegrityError as e:  # a damaged register or dataset: halt, as RL0 does, until acknowledged
        O.write_halt(root, list(e.args[0]) if e.args and isinstance(e.args[0], list) else [str(e)], now_fn())
        return dict(out, status="FAILED_INTEGRITY", exit_code=O.EXIT_HALTED, reason=str(e))
    ids = entry["trial_ids"]
    jobs = [{"kind": JOB_KIND, "params": {"trial_id": ids[a]}, "key": f"{plan_id}:{ids[a]}"} for a in ARMS]
    res = O.Orchestrator(root, handlers={JOB_KIND: make_handler(root)}, now_fn=now_fn).run_cycle(jobs)
    out.update(plan_id=plan_id, trial_ids=ids, cycle_status=res["status"], power=plan["power"],
               arms={a: plan["arms"][a]["symbols"] for a in ARMS})
    if res["exit_code"] != O.EXIT_OK:
        return dict(out, status="FAILED_CYCLE", exit_code=res["exit_code"], reason=f"RL0 cycle: {res['status']}")
    ev = evaluate_plan(root, plan_id)
    e = ev.get("evaluation") or {}
    out.update(evaluation_status=e.get("status", ev["status"]), evaluation_path=ev.get("path"),
               evaluation_written=ev["status"] != "EXISTS")
    if e.get("status") != "EVALUATED":
        return dict(out, status="NOT_EVALUATED", exit_code=EXIT_NOT_EVALUATED,
                    reason=str(e.get("rejected") or ev.get("reason") or ev["status"]))
    out.update(status="COMPARED", exit_code=O.EXIT_OK, label=e["label"],
               paired={k: e["paired"][k] for k in ("mean", "ci_low", "ci_high", "p_two_sided", "holm_adjusted_p")},
               arm_labels={a: e["arms_detail"][a]["label"] for a in ARMS},
               arm_summary={a: {k: e["arms_detail"][a]["metrics"][k] for k in
                                ("total_net_return", "max_drawdown", "total_cost", "effective_positions_mean",
                                 "max_cluster_weight", "mean_aggregate_beta", "forced_delisting_exits")}
                            for a in ARMS})
    return out


def main(argv=None) -> int:
    removed = shadow_task().strip_credentials(os.environ)
    p = argparse.ArgumentParser(prog="universe_comparison",
                                description="Synthetic universe comparison harness (research only, offline)")
    p.add_argument("--state-dir", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="plan, register, simulate and compare (needs --state-dir)")
    r.add_argument("--world", choices=WORLDS, default="planted")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--narrow", type=int, default=8)
    r.add_argument("--broad", type=int, default=50)
    r.add_argument("--holdout", type=int, default=730)
    s = sub.add_parser("status", help="show a registered plan's evaluation (read-only)")
    s.add_argument("--plan", required=True)
    h = sub.add_parser("plan-holdout", help="planned minimum held-out bars from explicit test parameters")
    h.add_argument("--effect", type=float, required=True, help="minimum detectable mean difference per bar")
    h.add_argument("--sd", type=float, required=True, help="assumed sd of the per-bar difference")
    h.add_argument("--alpha", type=float, default=0.05)
    h.add_argument("--power", type=float, default=0.8)
    h.add_argument("--family-size", type=int, default=3)
    h.add_argument("--one-sided", action="store_true")
    h.add_argument("--variance-inflation", type=float, default=1.0)
    a = p.parse_args(argv)
    if a.cmd == "plan-holdout":
        try:
            res = planned_min_holdout({"effect_per_bar": a.effect, "sd_per_bar": a.sd, "alpha": a.alpha,
                                       "family_size": a.family_size, "power": a.power, "two_sided": not a.one_sided,
                                       "variance_inflation": a.variance_inflation})
        except ComparisonError as e:
            print(json.dumps({"status": "REFUSED", "reason": str(e)}))
            return O.EXIT_REFUSED
        print(json.dumps(dict(res, status="PLANNED", note="planning arithmetic only; nothing was run or written"),
                         indent=1, sort_keys=True))
        return O.EXIT_OK
    if not a.state_dir:
        print(json.dumps({"status": "REFUSED", "reason": f"{a.cmd} needs an explicit --state-dir"}))
        return O.EXIT_REFUSED
    if a.cmd == "status":
        path = os.path.join(_plan_dir(os.path.abspath(a.state_dir), a.plan), "evaluation.json")
        ev = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None
        print(json.dumps({"plan_id": a.plan, "evaluation": ev and {"status": ev["status"], "label": ev.get("label")}},
                         indent=1, sort_keys=True))
        return O.EXIT_OK
    out = run(a.state_dir, a.world, a.seed, a.narrow, a.broad, a.holdout)
    out["credential_variables_removed"] = len(removed)
    print(json.dumps(out, indent=1, sort_keys=True))
    return out["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
