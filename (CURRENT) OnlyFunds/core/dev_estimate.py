"""Offline DEV estimate for the paper-test preregistration (P3). DEV / FIXTURE ONLY; no LLM, no network.

From EXPLORATION bars read through the intake (``core.market_intake``, one verified reader per command) and the
per-pair costs of one pinned calibration run (``core.cost_calibration``), it computes:
1. **Candidate list** (pack 3.1, steps 1-4): the pool is every EXPLORATION series; pairs are excluded by declared
   category (stablecoin or fiat, wrapped or staked, commodity-backed, leveraged), for having no bar on the pool date,
   for fewer than ``history_bars`` unbroken daily bars ending on it, or for having no calibrated cost; the rest are
   ranked by median quote volume (close x volume) over the volume window, ties by symbol, and the top ``top_n`` kept.
   Every exclusion is logged with its reason.
2. **Cluster map** (pack 3.3): Pearson correlations of daily log returns over the cluster window (pairwise-complete
   days), distance ``1 - rho``, average-linkage hierarchical clustering cut at ``n_clusters``. Ties are broken by the
   smallest member symbol; labels are numbered by each cluster's smallest symbol, so the map is reproducible.
3. **DEV windows** (pack 3.5): each window is a 120-bar warm-up followed by ``eval_bars`` bars. The point-in-time
   screen and the arms (narrow = top N, broad = top M of the one ranking) use warm-up bars only; both arms are then
   simulated over the evaluation bars with the evaluator's per-pair cost simulation (``core.paper_wire.simulate``),
   unchanged, plus a cost-stress run.
4. **Variance of the daily net difference broad - narrow**, pooled over the windows (aligned bar by bar): the
   sample standard deviation and a variance inflation from its autocorrelation, ``1 + 2 * sum_k (1 - k / (L + 1))
   * rho_k`` for k = 1..L (Bartlett weights; lags never cross a window boundary), floored at 1.

**Configuration** (``DEV_CONFIG.json``) is explicit and disclosed in every output. The pack's recommended values are
fixture configuration here, not approved policy: the final universe policy, fees, capital, effect size and holdout
remain separate decisions, and nothing here sets them.

**Commands:**
- ``run --config <folder> --intake-state S --calibration-state C``: writes ``runs/<config sha256>/`` once. A repeat
  with unchanged inputs returns ``ALREADY_COMPUTED`` and writes nothing; changed inputs are refused.
- ``verify --run <config sha256> --intake-state S --calibration-state C``: re-hashes the stored outputs, recomputes
  everything from the intake and calibration and compares byte for byte (read-only).
- ``status``: stored runs (read-only).

**Fail closed:** a role other than EXPLORATION (``HOLDOUT_SEALED``, ``ROLE_REFUSED``), dates after the EXPLORATION
end, fixture runs over an intake that also holds non-fixture series or over a non-fixture calibration
(``MIXED_INPUTS``), a changed or missing pin (``INPUT_MISMATCH``, ``INPUT_MISSING``), too few pairs, bars or
overlapping returns (``INSUFFICIENT_*``), constant series (``DEGENERATE_SERIES``), an arm that never trades
(``NO_EXPOSURE``) and over-budget runs are rejected with nothing written. An intake that changes during the command
(``STATE_CHANGED``), damaged state (``STATE_INTEGRITY``), inputs that changed since a stored run
(``INPUT_CHANGED``), changed method sources (``METHOD_SOURCE_CHANGED``) and outputs that no longer reproduce
(``OUTPUT_MISMATCH``) are refused.

**Real EXPLORATION runs are disabled** (``REAL_DEV_RUNS = False``): only FIXTURE configurations over fixture symbols
(``ZZ…USDT``) and a FIXTURE calibration run. Every output is labelled DEV / FIXTURE and ineligible for profitability
claims, confirmatory evidence, promotion and use as an approved plan input.

Exit codes: 0 done, already done or verified; 2 rejected; 15 refused.
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import sys
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core import cost_calibration as CC
from core import market_intake as MI
from core import paper_contract as PC
from core import paper_wire as PW
from core import universe_comparison as U
from core.research_engine import datasets as RD
from core.research_engine.jobs import StoreBusy, canonical, held_lock, iso, sha256_bytes, utcnow

CONFIG_SCHEMA = "of2.dev_estimate_config.v1"
CONFIG_NAME = "DEV_CONFIG.json"
FIXTURE, REAL = "FIXTURE", "REAL"
REAL_DEV_RUNS = False
SOURCES = ("core/dev_estimate.py", "core/paper_wire.py", "core/paper_contract.py", "core/universe_comparison.py",
           "core/market_intake.py", "core/cost_calibration.py", "core/research_engine/datasets.py",
           "core/research_engine/jobs.py")
LABEL = ("DEV / FIXTURE ONLY: development estimates from fixture symbols and a fixture calibration. Ineligible for "
         "any profitability or performance claim, for confirmatory evidence, for promotion and as an approved plan "
         "input.")
FLAGS_FALSE = tuple(PC.FLAGS_FALSE) + ("approved_plan_input",)
CATEGORIES = ("stablecoin_or_fiat", "wrapped_or_staked", "commodity_backed", "leveraged")
OUTPUTS = ("candidates.json", "clusters.json", "dev_series.json", "dev_estimate.json")
DAY_MS = MI.DAY_MS
EXIT_OK, EXIT_REJECTED, EXIT_REFUSED = 0, 2, 15
Refusal = MI.Refusal
_p, _sorted = MI._p, MI._sorted
BASE_RE = re.compile(r"^[A-Z0-9]{1,26}$")
WINDOW_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
ASSUMPTIONS = [
    "The candidate list and cluster map use EXPLORATION data through the pool date, as they will at the lock, so "
    "DEV windows inside 2024 run on a universe chosen with knowledge of later 2024 bars; only the warm-up screen and "
    "the arm choice inside each window are point-in-time.",
    "DEV windows overlap the calibration data window: per-pair costs are the pinned calibration's, applied to every "
    "window unchanged.",
    "Category exclusions match the base asset (the symbol without USDT; fixture symbols also without the ZZ prefix) "
    "against the declared lists exactly; no pattern matching.",
    "Correlations use pairwise-complete daily log returns inside the cluster window; average linkage uses the exact "
    "mean pairwise distance; ties go to the smallest member symbol.",
    "The difference series is net(broad) - net(narrow) on the same bars, per window; the pooled standard deviation "
    "uses n - 1; autocorrelations are pooled within windows and never cross a window boundary.",
    "The variance inflation is the Bartlett-weighted autocorrelation sum to max_lag, floored at 1; it widens the "
    "planned test only.",
    "Starting capital, fee and impact values are the disclosed fixture configuration and the fixture calibration's; "
    "impact depends on trade size, so results change with capital.",
]
DECISIONS_LEFT_OPEN = [
    "final universe policy: exclusion lists, pool date, history, top N, screen threshold and arm sizes",
    "fees: actual regular-tier fee evidence and a REAL calibration",
    "starting capital (D-P4)",
    "effect size per bar (D-P5); this run reports sd and variance inflation only and computes no minimum holdout",
    "holdout length, cap and access",
]


def default_state_dir() -> str:
    return os.path.join(os.environ.get("OF2_STATE_DIR") or os.path.join(MI.APP_ROOT, "state"), "dev_estimate")


def _date(v) -> Optional[date]:
    try:
        return date.fromisoformat(v) if isinstance(v, str) else None
    except ValueError:
        return None


def _day(ms: int) -> date:
    return date(1970, 1, 1) + timedelta(days=ms // DAY_MS)


def _mean(x) -> float:
    return U.fsum(x) / len(x)


def _sd(x) -> float:
    m = _mean(x)
    return math.sqrt(math.fsum((v - m) ** 2 for v in x) / (len(x) - 1))


def sha_obj(obj) -> str:
    return sha256_bytes(canonical(obj).encode())


# ===================================================================================== the configuration
def check_config(cfg: Any) -> List[Dict[str, str]]:
    f = CONFIG_NAME
    keys = {"schema", "mode", "role", "prepared_by", "calibration", "candidates", "clusters", "arms", "windows",
            "rules", "costs", "variance", "budgets"}
    if not isinstance(cfg, dict) or set(cfg) != keys:
        return [_p("CONFIG_SCHEMA", f"the configuration must have exactly the keys {sorted(keys)}", f)]
    P: List[Dict[str, str]] = []
    last = MI.EXPLORATION_LAST
    if cfg["schema"] != CONFIG_SCHEMA:
        P.append(_p("CONFIG_SCHEMA", f"schema must be {CONFIG_SCHEMA!r}", f))
    if cfg["mode"] not in (FIXTURE, REAL):
        P.append(_p("CONFIG_SCHEMA", "mode must be FIXTURE or REAL", f))
    elif cfg["mode"] == REAL and not REAL_DEV_RUNS:
        P.append(_p("REAL_DEV_DISABLED", "DEV runs on real EXPLORATION data are disabled in this code version; "
                    "enabling them needs a separately approved batch", f))
    if cfg["role"] == MI.HOLDOUT:
        P.append(_p("HOLDOUT_SEALED", "holdout bars are never read by a DEV run", f))
    elif cfg["role"] != MI.EXPLORATION:
        P.append(_p("ROLE_REFUSED", f"a DEV run reads EXPLORATION only; role {cfg['role']!r} is refused", f))
    if not isinstance(cfg["prepared_by"], str) or not cfg["prepared_by"].strip():
        P.append(_p("CONFIG_SCHEMA", "prepared_by must be named", f))
    c = cfg["calibration"]
    if not isinstance(c, dict) or set(c) != {"plan_sha256", "calibration_sha256"} or not all(
            isinstance(v, str) and MI.HEX64_RE.fullmatch(v) for v in c.values()):
        P.append(_p("CONFIG_SCHEMA", "calibration must pin plan_sha256 and calibration_sha256", f))

    # ---- candidates (3.1)
    ca = cfg["candidates"]
    if not isinstance(ca, dict) or set(ca) != {"pool_date", "history_bars", "volume_window", "top_n",
                                               "excluded_bases"}:
        P.append(_p("CONFIG_SCHEMA", "candidates must be exactly pool_date, history_bars, volume_window, top_n, "
                    "excluded_bases", f))
    else:
        pool = _date(ca["pool_date"])
        vw = ca["volume_window"]
        vw = [_date(x) for x in vw] if isinstance(vw, list) and len(vw) == 2 else None
        if pool is None or not PC._int(ca["history_bars"], 2) or not PC._int(ca["top_n"]) or not vw or None in vw:
            P.append(_p("CONFIG_SCHEMA", "pool_date and volume_window must be dates, history_bars an integer >= 2 "
                        "and top_n a positive integer", f))
        elif pool > last:
            P.append(_p("ROLE_REFUSED", f"pool_date must be on or before {last.isoformat()} (EXPLORATION)", f))
        elif vw[1] != pool or vw[0] > vw[1] or (vw[1] - vw[0]).days + 1 > ca["history_bars"]:
            P.append(_p("CONFIG_SCHEMA", "the volume window must end on the pool date and lie inside the required "
                        "unbroken history", f))
        ex = ca["excluded_bases"]
        if not isinstance(ex, dict) or set(ex) != set(CATEGORIES) or not all(
                isinstance(v, list) and all(isinstance(b, str) and BASE_RE.fullmatch(b) for b in v)
                for v in ex.values()):
            P.append(_p("CONFIG_SCHEMA", f"excluded_bases must list base assets for exactly {list(CATEGORIES)}", f))
        else:
            flat = [b for v in ex.values() for b in v]
            if len(flat) != len(set(flat)):
                P.append(_p("CONFIG_SCHEMA", "a base asset may appear in one exclusion category only", f))

    # ---- clusters (3.3)
    cl = cfg["clusters"]
    if not isinstance(cl, dict) or set(cl) != {"window", "n_clusters", "min_overlap_returns"}:
        P.append(_p("CONFIG_SCHEMA", "clusters must be exactly window, n_clusters, min_overlap_returns", f))
    else:
        w = [_date(x) for x in cl["window"]] if isinstance(cl["window"], list) and len(cl["window"]) == 2 else None
        if not w or None in w or w[0] >= w[1] or not PC._int(cl["n_clusters"], 2) or \
                not PC._int(cl["min_overlap_returns"], 10):
            P.append(_p("CONFIG_SCHEMA", "the cluster window must be two increasing dates, n_clusters >= 2 and "
                        "min_overlap_returns >= 10", f))
        elif w[1] > last:
            P.append(_p("ROLE_REFUSED", f"the cluster window must end on or before {last.isoformat()}", f))

    # ---- arms
    a = cfg["arms"]
    if not isinstance(a, dict) or set(a) != {"narrow", "broad"}:
        P.append(_p("CONFIG_SCHEMA", "arms must be exactly narrow and broad", f))
    else:
        try:
            U.check_sizes(a["narrow"], a["broad"])
        except U.PlanInvalid as e:
            P.append(_p("CONFIG_SCHEMA", f"arms: {e}", f))

    # ---- windows (3.5)
    ws = cfg["windows"]
    evals = []
    if not isinstance(ws, list) or not 1 <= len(ws) <= 24:
        P.append(_p("CONFIG_SCHEMA", "windows must be a list of 1 to 24 windows", f))
    else:
        for i, w in enumerate(ws):
            w0 = _date(w.get("warmup_first")) if isinstance(w, dict) else None
            if not isinstance(w, dict) or set(w) != {"id", "warmup_first", "eval_bars"} or w0 is None or \
                    not isinstance(w["id"], str) or not WINDOW_ID_RE.fullmatch(w["id"]) or \
                    not PC._int(w["eval_bars"], 2):
                P.append(_p("CONFIG_SCHEMA", f"window {i}: must be exactly id, warmup_first (a date) and eval_bars "
                            "(an integer >= 2)", f))
                continue
            e0 = w0 + timedelta(days=MI.WARMUP_BARS)
            e1 = e0 + timedelta(days=w["eval_bars"] - 1)
            if e1 > last:
                P.append(_p("ROLE_REFUSED", f"window {w['id']}: ends {e1.isoformat()}, after the EXPLORATION end "
                            f"{last.isoformat()}", f))
            evals.append((e0, e1, w["id"], w["eval_bars"]))
        if len({e[2] for e in evals}) != len(evals):
            P.append(_p("CONFIG_SCHEMA", "window ids must be unique", f))
        evals.sort()
        for x, y in zip(evals, evals[1:]):
            if y[0] <= x[1]:
                P.append(_p("WINDOW_OVERLAP", f"the evaluation bars of {x[2]} and {y[2]} overlap; pooled bars must be "
                            "distinct", f))

    # ---- rules: the evaluator's signal, screen and risk keys
    r = cfg["rules"]
    if not isinstance(r, dict) or set(r) != {"signal", "screen", "risk"}:
        P.append(_p("CONFIG_SCHEMA", "rules must be exactly signal, screen, risk", f))
    else:
        if r["signal"] != PC.SIGNAL:
            P.append(_p("CONFIG_SCHEMA", f"signal must be {PC.SIGNAL}", f))
        sc, rk = r["screen"], r["risk"]
        if not isinstance(sc, dict) or set(sc) != PC.SCREEN_KEYS or not (
                PC._int(sc["volume_lookback_bars"]) and PC._int(sc["min_listing_age_bars"])
                and PC._num(sc["min_median_quote_volume"], False) and isinstance(sc["excluded_symbols"], list)):
            P.append(_p("CONFIG_SCHEMA", f"screen must be exactly {sorted(PC.SCREEN_KEYS)}", f))
        elif max(sc["volume_lookback_bars"], sc["min_listing_age_bars"]) > MI.WARMUP_BARS:
            P.append(_p("CONFIG_SCHEMA", "screen lookbacks must fit inside the 120-bar warm-up", f))
        if not isinstance(rk, dict) or set(rk) != PC.RISK_KEYS or not all(PC._num(rk[k]) for k in PC.RISK_KEYS) \
                or not (PC._int(rk["beta_lookback_bars"]) and PC._int(rk["beta_min_obs"])):
            P.append(_p("CONFIG_SCHEMA", f"risk must be exactly {sorted(PC.RISK_KEYS)}, all positive", f))
        elif rk["beta_lookback_bars"] > MI.WARMUP_BARS:
            P.append(_p("CONFIG_SCHEMA", "the beta lookback must fit inside the 120-bar warm-up", f))
    co = cfg["costs"]
    if not isinstance(co, dict) or set(co) != {"delist_exit_multiplier", "stress_multiplier"} or not all(
            PC._num(v) and v >= 1 for v in co.values()):
        P.append(_p("CONFIG_SCHEMA", "costs must be exactly delist_exit_multiplier and stress_multiplier, both >= 1",
                    f))
    v = cfg["variance"]
    if not isinstance(v, dict) or set(v) != {"method", "max_lag", "min_total_bars"} or v["method"] != "bartlett" \
            or not PC._int(v["max_lag"]) or not PC._int(v["min_total_bars"], 2):
        P.append(_p("CONFIG_SCHEMA", "variance must be exactly method 'bartlett', max_lag >= 1 and "
                    "min_total_bars >= 2", f))
    elif evals and v["max_lag"] >= min(e[3] for e in evals):
        P.append(_p("CONFIG_SCHEMA", "max_lag must be shorter than every window's evaluation bars", f))
    b = cfg["budgets"]
    if not isinstance(b, dict) or set(b) != {"max_symbols", "max_seconds"} or not (
            PC._int(b["max_symbols"]) and PC._num(b["max_seconds"])):
        P.append(_p("CONFIG_SCHEMA", "budgets must be exactly positive max_symbols and max_seconds", f))
    return _sorted(P)


def read_config_folder(folder: str) -> Tuple[Optional[bytes], Any, List[Dict[str, str]]]:
    folder = os.path.abspath(folder)
    if MI._is_link(folder) or not os.path.isdir(folder):
        return None, None, [_p("UNSAFE_PATH", "the configuration folder must be a real folder")]
    P = [x for x in MI._scan_bundle(folder, {CONFIG_NAME}) if x["code"] != "MISSING_FILE"]
    try:
        raw = MI._read_regular(os.path.join(folder, CONFIG_NAME), MI.MAX_CALIBRATION_BYTES)
        return raw, MI._strict_json(raw), P
    except (OSError, ValueError, UnicodeDecodeError) as e:
        return None, None, P + [_p("CONFIG_SCHEMA", f"{CONFIG_NAME} unreadable or not strict JSON ({e})",
                                   CONFIG_NAME)]


# ===================================================================================== inputs
def load_costs(cfg: Dict[str, Any], calibration_state: str) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Per-pair costs from the pinned calibration run, re-hashed now. Returns (problems, costs)."""
    st = CC.CalibrationState(calibration_state)
    led = st.ledger()
    pin = cfg["calibration"]
    run = led["runs"].get(pin["plan_sha256"])
    if run is None:
        return [_p("INPUT_MISSING", "the pinned calibration run does not exist in the calibration state")], {}
    if run["calibration_sha256"] != pin["calibration_sha256"]:
        return [_p("INPUT_MISMATCH", "the calibration record hash differs from the configuration's pin")], {}
    P = []
    if cfg["mode"] == FIXTURE and run["mode"] != CC.FIXTURE:
        P.append(_p("MIXED_INPUTS", "a FIXTURE DEV run needs a FIXTURE calibration"))
    raw = MI._read_regular(os.path.join(st.run_dir(pin["plan_sha256"]), "calibration", MI.CALIBRATION_NAME),
                           MI.MAX_CALIBRATION_BYTES)
    if sha256_bytes(raw) != pin["calibration_sha256"]:
        raise Refusal("STATE_INTEGRITY", "the calibration record on disk differs from its pinned hash")
    comp = json.loads(raw.decode("utf-8"))["components"]
    for k in ("spread", "slippage"):
        if comp[k]["data_role"] != MI.EXPLORATION or date.fromisoformat(comp[k]["data_window"][1]) > \
                MI.EXPLORATION_LAST:
            P.append(_p("ROLE_REFUSED", f"the calibration's {k} data is not EXPLORATION-only"))
    hs, sl = comp["spread"]["parameters"], comp["slippage"]["parameters"]
    costs = {"model": "per_pair_calibrated: fee + half_spread[pair] + Y * sigma_daily[pair] * sqrt(trade / ADV_t)",
             "fee_per_side": comp["fee"]["parameters"]["taker_per_side"], "impact_y": sl["Y"],
             "half_spread": dict(sorted(hs.items())),
             "sigma_daily": {s: sl[f"{s}.sigma_daily"] for s in sorted(hs) if f"{s}.sigma_daily" in sl},
             "status": {k: v["status"] for k, v in sorted(comp.items())},
             "data_window": comp["spread"]["data_window"], "calibration_mode": run["mode"],
             "plan_sha256": pin["plan_sha256"], "calibration_sha256": pin["calibration_sha256"], **cfg["costs"]}
    return _sorted(P), costs


def pool_symbols(cfg: Dict[str, Any], ledger: Dict[str, Any]) -> Tuple[List[Dict[str, str]], List[str]]:
    syms = sorted(s for (role, s) in ledger["series"] if role == MI.EXPLORATION)
    P = []
    if cfg["mode"] == FIXTURE:
        other = [s for s in syms if not s.startswith(CC.FIXTURE_PREFIX)]
        if other:
            P.append(_p("MIXED_INPUTS", f"the intake also holds non-fixture EXPLORATION series ({', '.join(other[:5])}"
                        f"{', …' if len(other) > 5 else ''}); a FIXTURE DEV run refuses mixed inputs"))
    if not syms:
        P.append(_p("INSUFFICIENT_PAIRS", "the intake holds no EXPLORATION series"))
    elif len(syms) > cfg["budgets"]["max_symbols"]:
        P.append(_p("BUDGET_EXCEEDED", f"{len(syms)} pool symbols > max_symbols {cfg['budgets']['max_symbols']}"))
    return P, syms


def inputs_record(cfg_sha: str, fps: Dict[str, str], costs: Dict[str, Any]) -> Dict[str, Any]:
    return {"config_sha256": cfg_sha, "intake_policy_sha256": MI.policy_sha256(), "role": MI.EXPLORATION,
            "pool_fingerprints": dict(sorted(fps.items())),
            "calibration": {"plan_sha256": costs["plan_sha256"], "calibration_sha256": costs["calibration_sha256"],
                            "mode": costs["calibration_mode"], "data_window": costs["data_window"]}}


# ===================================================================================== 3.1 candidates
def unbroken_bars(rows: List[Dict[str, Any]], end_ms: int) -> int:
    """Consecutive daily bars ending exactly at ``end_ms`` (0 if there is no bar then)."""
    n, want = 0, end_ms
    for r in reversed(rows):
        t = r["created_at"]
        if t > want:
            continue
        if t != want:
            break
        n, want = n + 1, want - DAY_MS
    return n


def base_asset(symbol: str, mode: str) -> str:
    b = symbol[:-4]
    return b[len(CC.FIXTURE_PREFIX):] if mode == FIXTURE and b.startswith(CC.FIXTURE_PREFIX) else b


def build_candidates(cfg: Dict[str, Any], rows: Dict[str, List[Dict[str, Any]]], fps: Dict[str, str],
                     costs: Dict[str, Any]) -> Dict[str, Any]:
    c = cfg["candidates"]
    pool_ms = PC.day_ms(date.fromisoformat(c["pool_date"]))
    v0, v1 = (PC.day_ms(date.fromisoformat(x)) for x in c["volume_window"])
    cat_of = {b: k for k in CATEGORIES for b in c["excluded_bases"][k]}
    excluded: Dict[str, Dict[str, Any]] = {}
    ranked = []
    for s in sorted(rows):
        rr = [r for r in rows[s] if r["created_at"] <= pool_ms]
        base = base_asset(s, cfg["mode"])
        if base in cat_of:
            excluded[s] = {"code": "CATEGORY_EXCLUDED", "category": cat_of[base],
                           "detail": f"base asset {base} is listed under {cat_of[base]}"}
        elif not rr or rr[-1]["created_at"] != pool_ms:
            excluded[s] = {"code": "NO_BAR_ON_POOL_DATE", "detail": f"no bar on {c['pool_date']}"}
        elif unbroken_bars(rr, pool_ms) < c["history_bars"]:
            excluded[s] = {"code": "INSUFFICIENT_HISTORY",
                           "detail": f"{unbroken_bars(rr, pool_ms)} unbroken daily bars end on {c['pool_date']}; "
                                     f"{c['history_bars']} are required"}
        elif s not in costs["half_spread"] or s not in costs["sigma_daily"]:
            excluded[s] = {"code": "NO_CALIBRATED_COST", "detail": "the pinned calibration has no cost for this pair"}
        else:
            med = statistics.median([r["close"] * r["volume"] for r in rr if v0 <= r["created_at"] <= v1])
            if not med > 0:
                excluded[s] = {"code": "ZERO_VOLUME", "detail": "median quote volume is not positive"}
            else:
                ranked.append({"symbol": s, "median_quote_volume": float(med), "fingerprint": fps[s]})
    ranked.sort(key=lambda r: (-r["median_quote_volume"], r["symbol"]))
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
        if i > c["top_n"]:
            excluded[r["symbol"]] = {"code": "BELOW_TOP_N", "rank": i,
                                     "detail": f"rank {i} by median quote volume; top {c['top_n']} kept"}
    keep = ranked[:c["top_n"]]
    counts: Dict[str, int] = {}
    for e in excluded.values():
        counts[e["code"]] = counts.get(e["code"], 0) + 1
    return {"schema": "of2.dev_candidates.v1", "mode": cfg["mode"], "role": MI.EXPLORATION,
            "rule": {**c, "rank_by": "median quote volume (close x volume) over the volume window; ties by symbol",
                     "steps": ["pool: every EXPLORATION series", "category exclusions (base asset)",
                               "a bar on the pool date", "history_bars unbroken daily bars ending on the pool date",
                               "a calibrated cost", "top_n by median quote volume"]},
            "pool": {"size": len(rows), "fingerprints": dict(sorted(fps.items()))},
            "candidates": keep, "excluded": dict(sorted(excluded.items())), "exclusion_counts": dict(sorted(counts.items())),
            "label": LABEL, **{k: False for k in FLAGS_FALSE}}


# ===================================================================================== 3.3 clusters
def correlations(symbols: List[str], rows: Dict[str, List[Dict[str, Any]]], first: date, last: date,
                 min_overlap: int) -> Tuple[List[Dict[str, str]], np.ndarray, np.ndarray]:
    """Pairwise-complete Pearson correlations of daily log returns inside [first, last]."""
    n_days, base, k = (last - first).days + 1, PC.day_ms(first), len(symbols)
    logc = np.full((n_days, k), np.nan)
    for j, s in enumerate(symbols):
        for r in rows[s]:
            g = (r["created_at"] - base) // DAY_MS
            if 0 <= g < n_days:
                logc[g, j] = math.log(r["close"])
    ret = logc[1:] - logc[:-1]
    P: List[Dict[str, str]] = []
    rho, overlap = np.eye(k), np.zeros((k, k), dtype=int)
    for j, s in enumerate(symbols):
        col = ret[np.isfinite(ret[:, j]), j].tolist()
        overlap[j, j] = len(col)
        if len(col) < 2 or _sd(col) == 0:
            P.append(_p("DEGENERATE_SERIES", f"{s}: constant or missing log returns in the cluster window", s))
    if P:
        return P, rho, overlap
    for i in range(k):
        for j in range(i + 1, k):
            m = np.isfinite(ret[:, i]) & np.isfinite(ret[:, j])
            n = int(m.sum())
            overlap[i, j] = overlap[j, i] = n
            if n < min_overlap:
                P.append(_p("INSUFFICIENT_OVERLAP", f"{symbols[i]} and {symbols[j]} share {n} daily returns; "
                            f"{min_overlap} are required"))
                continue
            x, y = ret[m, i].tolist(), ret[m, j].tolist()
            mx, my = math.fsum(x) / n, math.fsum(y) / n
            sxx = math.fsum((a - mx) ** 2 for a in x)
            syy = math.fsum((b - my) ** 2 for b in y)
            if not (sxx > 0 and syy > 0):
                P.append(_p("DEGENERATE_SERIES", f"{symbols[i]} or {symbols[j]} is constant on their common days"))
                continue
            sxy = math.fsum((a - mx) * (b - my) for a, b in zip(x, y))
            rho[i, j] = rho[j, i] = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    return _sorted(P), rho, overlap


def average_linkage(symbols: List[str], dist: np.ndarray, n_clusters: int) -> Dict[str, Any]:
    """Agglomerative average linkage (exact mean pairwise distance), stopped at ``n_clusters``. Ties go to the pair
    whose smallest member symbols sort first; labels are numbered by each cluster's smallest symbol."""
    order = sorted(range(len(symbols)), key=lambda i: symbols[i])
    groups: List[List[int]] = [[i] for i in order]
    key = lambda g: symbols[g[0]]  # noqa: E731  (members are kept sorted by symbol)
    memo: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], float] = {}

    def d(a: List[int], b: List[int]) -> float:
        k = (tuple(a), tuple(b))
        if k not in memo:
            memo[k] = math.fsum(float(dist[i, j]) for i in a for j in b) / (len(a) * len(b))
        return memo[k]

    merges = []
    while len(groups) > n_clusters:
        best = None
        for x in range(len(groups)):
            for y in range(x + 1, len(groups)):
                cand = (d(groups[x], groups[y]), key(groups[x]), key(groups[y]))
                if best is None or cand < best[0]:
                    best = (cand, x, y)
        (dd, _, _), x, y = best
        a, b = groups[x], groups[y]
        merged = sorted(a + b, key=lambda i: symbols[i])
        merges.append({"step": len(merges) + 1, "a": [symbols[i] for i in a], "b": [symbols[i] for i in b],
                       "distance": dd, "size": len(merged)})
        groups = sorted([g for k, g in enumerate(groups) if k not in (x, y)] + [merged], key=key)
    labels = {symbols[i]: n for n, g in enumerate(groups) for i in g}
    return {"clusters": dict(sorted(labels.items())), "sizes": [len(g) for g in groups],
            "members": [[symbols[i] for i in g] for g in groups], "merges": merges}


def build_clusters(cfg: Dict[str, Any], cands: Dict[str, Any],
                   rows: Dict[str, List[Dict[str, Any]]]) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    cl = cfg["clusters"]
    syms = sorted(r["symbol"] for r in cands["candidates"])
    if len(syms) < cl["n_clusters"]:
        return [_p("INSUFFICIENT_PAIRS", f"{len(syms)} candidates cannot form {cl['n_clusters']} clusters")], {}
    w0, w1 = (date.fromisoformat(x) for x in cl["window"])
    P, rho, overlap = correlations(syms, rows, w0, w1, cl["min_overlap_returns"])
    if P:
        return P, {}
    link = average_linkage(syms, 1.0 - rho, cl["n_clusters"])
    corr = [[float(v) for v in row] for row in rho]
    off = [int(overlap[i, j]) for i in range(len(syms)) for j in range(i + 1, len(syms))]
    return [], {"schema": "of2.dev_clusters.v1", "mode": cfg["mode"], "role": MI.EXPLORATION,
                "rule": {**cl, "returns": "daily log returns, pairwise-complete days inside the window",
                         "distance": "1 - Pearson rho", "linkage": "average (exact mean pairwise distance)",
                         "ties": "smallest member symbol first", "labels": "numbered by each cluster's smallest symbol"},
                "symbols": syms, **link, "correlation": corr, "correlation_sha256": sha_obj(corr),
                "overlap_returns": {"min": min(off) if off else None, "max": max(off) if off else None},
                "label": LABEL, **{k: False for k in FLAGS_FALSE}}


# ===================================================================================== 3.5 DEV windows
def window_panel(symbols: List[str], clusters: Dict[str, int], rows: Dict[str, List[Dict[str, Any]]], first: date,
                 last: date) -> U.Panel:
    n, base = (last - first).days + 1, PC.day_ms(first)
    close, qvol = np.full((n, len(symbols)), np.nan), np.full((n, len(symbols)), np.nan)
    for j, s in enumerate(symbols):
        for r in rows[s]:
            g = (r["created_at"] - base) // DAY_MS
            if 0 <= g < n:
                close[g, j], qvol[g, j] = r["close"], r["close"] * r["volume"]
    return U.Panel(symbols, [clusters[s] for s in symbols], close, qvol, base, DAY_MS)


def run_window(cfg: Dict[str, Any], win: Dict[str, Any], clusters: Dict[str, int],
               rows: Dict[str, List[Dict[str, Any]]], costs: Dict[str, Any]) -> Tuple[List[Dict[str, str]],
                                                                                      Dict[str, Any]]:
    w0 = date.fromisoformat(win["warmup_first"])
    start, end = MI.WARMUP_BARS, MI.WARMUP_BARS + win["eval_bars"]
    last = w0 + timedelta(days=end - 1)
    syms = sorted(clusters)
    panel = window_panel(syms, clusters, rows, w0, last)
    rules = cfg["rules"]
    scr = U.screen(panel.upto(start), rules)                      # warm-up bars only
    try:
        arms = U.choose_arms(scr, cfg["arms"]["narrow"], cfg["arms"]["broad"])
    except U.PlanInvalid as e:
        return [_p("INSUFFICIENT_PAIRS", f"window {win['id']}: {e}")], {}
    ca = PW.cost_arrays(panel, costs)
    sim, stress = {}, {}
    P = []
    for arm in U.ARMS:
        sim[arm] = PW.simulate(panel, arms[arm]["symbols"], start, end, rules, ca)
        stress[arm] = PW.simulate(panel, arms[arm]["symbols"], start, end, rules, ca, mult=costs["stress_multiplier"])
        if not sim[arm]["positions"].max() > 0:
            P.append(_p("NO_EXPOSURE", f"window {win['id']}: the {arm} arm never held a position"))
    if P:
        return P, {}
    n, b = sim["narrow"], sim["broad"]
    series = {"open_ms": [panel.open_ms(g) for g in range(start, end)],
              "diff_net": (b["net"] - n["net"]).tolist(), "diff_gross": (b["gross"] - n["gross"]).tolist(),
              "diff_cost": (b["cost"] - n["cost"]).tolist(),
              "diff_net_stress": (stress["broad"]["net"] - stress["narrow"]["net"]).tolist(),
              **{f"{arm}_{k}": sim[arm][k].tolist() for arm in U.ARMS for k in ("net", "gross", "cost")},
              **{f"{arm}_net_stress": stress[arm]["net"].tolist() for arm in U.ARMS}}
    metrics = {arm: {"symbols": arms[arm]["symbols"], "size": arms[arm]["size"],
                     "total_net_return": float(np.prod(1.0 + sim[arm]["net"]) - 1.0),
                     "total_cost": U.fsum(sim[arm]["cost"]), "mean_exposure": _mean(sim[arm]["exposure"]),
                     "mean_positions": _mean(sim[arm]["positions"]), "max_cluster": float(sim[arm]["max_cluster"].max()),
                     "max_agg_beta": float(sim[arm]["agg_beta"].max()), "turnover": U.fsum(sim[arm]["turnover"]),
                     "forced_delisting_exits": sim[arm]["forced_exits"],
                     "participation_clips": sim[arm]["participation_clips"],
                     "stress_total_net_return": float(np.prod(1.0 + stress[arm]["net"]) - 1.0)} for arm in U.ARMS}
    metrics["broad"]["size_requested"] = arms["broad"]["size_requested"]
    return [], {"id": win["id"], "warmup": [w0.isoformat(), (w0 + timedelta(days=start - 1)).isoformat()],
                "eval": [(w0 + timedelta(days=start)).isoformat(), last.isoformat()], "eval_bars": win["eval_bars"],
                "screen": scr, "arms": arms, "series": series, "arm_metrics": metrics}


def variance_estimate(windows: List[List[float]], max_lag: int) -> Dict[str, Any]:
    """Pooled sd (n - 1) and Bartlett variance inflation of the windows' difference series; lags stay inside each
    window. Raises ValueError for a constant series."""
    allv = [v for w in windows for v in w]
    n = len(allv)
    m = math.fsum(allv) / n
    ss = math.fsum((v - m) ** 2 for v in allv)
    if not (ss > 0 and math.isfinite(ss)):
        raise ValueError("the difference series is constant or not finite")
    acf = []
    for k in range(1, max_lag + 1):
        acf.append(math.fsum((w[t] - m) * (w[t + k] - m) for w in windows for t in range(len(w) - k)) / ss)
    raw = 1.0 + 2.0 * math.fsum((1.0 - k / (max_lag + 1.0)) * r for k, r in enumerate(acf, 1))
    sd = math.sqrt(ss / (n - 1))
    vif = max(1.0, raw)
    return {"n_bars": n, "mean": m, "sd_per_bar": sd, "acf": acf, "variance_inflation_raw": raw,
            "variance_inflation": vif, "floored": raw < 1.0, "sd_effective": sd * math.sqrt(vif)}


def summarise(name: str, windows: List[List[float]]) -> Dict[str, Any]:
    allv = [v for w in windows for v in w]
    return {f"mean_{name}": _mean(allv), f"sd_{name}": _sd(allv) if len(allv) > 1 else None}


# ===================================================================================== the computation
def compute(cfg: Dict[str, Any], cfg_raw: bytes, intake_state: str, costs: Dict[str, Any], t0: float):
    """(problems, output files, inputs, open reader). The caller confirms the reader before using the outputs."""
    reader = MI.IntakeState(intake_state).reader()
    P, syms = pool_symbols(cfg, reader.ledger)
    if P:
        return P, {}, {}, reader
    rows, fps = {}, {}
    end_ms = PC.day_ms(MI.EXPLORATION_LAST)
    for s in syms:
        series = reader.read_series(MI.EXPLORATION, s)          # re-hashed against the verified ledger
        rr = RD.csv_to_rows(series["csv"])
        if rr and rr[-1]["created_at"] > end_ms:
            raise Refusal("ROLE_REFUSED", f"{s}: EXPLORATION bars after {MI.EXPLORATION_LAST.isoformat()}")
        rows[s], fps[s] = rr, series["fingerprint"]
    cfg_sha = sha256_bytes(cfg_raw)
    inputs = inputs_record(cfg_sha, fps, costs)
    cands = build_candidates(cfg, rows, fps, costs)
    if len(cands["candidates"]) <= cfg["arms"]["narrow"]:
        return [_p("INSUFFICIENT_PAIRS", f"{len(cands['candidates'])} candidates; the narrow arm needs "
                   f"{cfg['arms']['narrow']} and the broad arm more")], {}, inputs, reader
    P, clus = build_clusters(cfg, cands, rows)
    if P:
        return P, {}, inputs, reader
    wins, P = [], []
    for win in cfg["windows"]:
        wp, w = run_window(cfg, win, clus["clusters"], rows, costs)
        P += wp
        if not wp:
            wins.append(w)
        if time.monotonic() - t0 > cfg["budgets"]["max_seconds"]:
            P.append(_p("BUDGET_EXCEEDED", f"more than max_seconds {cfg['budgets']['max_seconds']}"))
            break
    if P:
        return _sorted(P), {}, inputs, reader
    diffs = [w["series"]["diff_net"] for w in wins]
    va = cfg["variance"]
    total = sum(len(d) for d in diffs)
    if total < va["min_total_bars"]:
        return [_p("INSUFFICIENT_BARS", f"{total} pooled difference bars < min_total_bars {va['min_total_bars']}")], \
            {}, inputs, reader
    try:
        pooled = variance_estimate(diffs, va["max_lag"])
    except ValueError as e:
        return [_p("DEGENERATE_SERIES", str(e))], {}, inputs, reader
    per_window = []
    for w in wins:
        s = w["series"]
        try:
            ve = variance_estimate([s["diff_net"]], va["max_lag"])
        except ValueError:
            ve = None
        per_window.append({"id": w["id"], "eval": w["eval"], "n_bars": len(s["diff_net"]),
                           "narrow_size": w["arms"]["narrow"]["size"], "broad_size": w["arms"]["broad"]["size"],
                           "broad_size_requested": w["arms"]["broad"]["size_requested"],
                           "mean_diff_net": _mean(s["diff_net"]), "mean_diff_gross": _mean(s["diff_gross"]),
                           "mean_diff_cost": _mean(s["diff_cost"]), "mean_diff_net_stress": _mean(s["diff_net_stress"]),
                           "sd_per_bar": ve["sd_per_bar"] if ve else None,
                           "variance_inflation": ve["variance_inflation"] if ve else None,
                           "arm_costs": {a: w["arm_metrics"][a]["total_cost"] for a in U.ARMS}})
    cands_b, clus_b = MI._json_bytes(cands), MI._json_bytes(clus)
    series_b = MI._json_bytes({"schema": "of2.dev_series.v1", "mode": cfg["mode"], "config_sha256": cfg_sha,
                               "costs": {k: v for k, v in costs.items() if k not in ("half_spread", "sigma_daily")},
                               "windows": wins, "label": LABEL, **{k: False for k in FLAGS_FALSE}})
    est = {"schema": "of2.dev_estimate.v1", "mode": cfg["mode"], "role": MI.EXPLORATION, "config_sha256": cfg_sha,
           "config": cfg, "inputs": inputs, "inputs_sha256": sha_obj(inputs),
           "fingerprints": {"candidates.json": sha256_bytes(cands_b), "clusters.json": sha256_bytes(clus_b),
                            "dev_series.json": sha256_bytes(series_b), "correlation": clus["correlation_sha256"],
                            "windows_series": {w["id"]: sha_obj(w["series"]) for w in wins}},
           "source_sha256": PC.source_hashes(SOURCES),
           "candidates": {"n": len(cands["candidates"]), "pool": cands["pool"]["size"],
                          "exclusion_counts": cands["exclusion_counts"]},
           "clusters": {"n": len(clus["sizes"]), "sizes": clus["sizes"]},
           "power_inputs": {"sd_per_bar": pooled["sd_per_bar"], "variance_inflation": pooled["variance_inflation"],
                            "status": "DEV / FIXTURE estimate; not an approved plan input",
                            "effect_per_bar": "not set here: your decision (D-P5)"},
           "pooled": {**pooled, **summarise("diff_gross", [w["series"]["diff_gross"] for w in wins]),
                      **summarise("diff_cost", [w["series"]["diff_cost"] for w in wins]),
                      **summarise("diff_net_stress", [w["series"]["diff_net_stress"] for w in wins]),
                      "stress_multiplier": costs["stress_multiplier"]},
           "windows": per_window,
           "costs": {"model": costs["model"], "fee_per_side": costs["fee_per_side"], "impact_y": costs["impact_y"],
                     "status": costs["status"], "calibration_mode": costs["calibration_mode"]},
           "assumptions": ASSUMPTIONS, "decisions_left_open": DECISIONS_LEFT_OPEN,
           "known_bias": "pairs listed after the pool date can never enter; the universe is older, established pairs",
           "label": LABEL, **{k: False for k in FLAGS_FALSE}}
    files = {CONFIG_NAME: cfg_raw, "candidates.json": cands_b, "clusters.json": clus_b, "dev_series.json": series_b,
             "dev_estimate.json": MI._json_bytes(est)}
    return [], files, inputs, reader


def current_inputs(cfg: Dict[str, Any], cfg_sha: str, intake_state: str,
                   calibration_state: str) -> Optional[Dict[str, Any]]:
    """The inputs record from the verified ledgers now (no series reads), or None if a pin no longer resolves."""
    P, costs = load_costs(cfg, calibration_state)
    if P:
        return None
    led = MI.IntakeState(intake_state).ledger()
    fps = {s: v["fingerprint"] for (role, s), v in led["series"].items() if role == MI.EXPLORATION}
    return inputs_record(cfg_sha, fps, costs)


# ===================================================================================== state
class DevState:
    def __init__(self, state_dir: Optional[str] = None):
        self.dir = MI._check_state_dir(state_dir or default_state_dir())
        self.lock_path = os.path.join(self.dir, "dev.lock")

    def run_dir(self, sha: str) -> str:
        return os.path.join(self.dir, "runs", sha)

    _put = MI.IntakeState._put

    def stored(self, sha: str) -> Optional[Dict[str, Any]]:
        """The stored run's report with every output re-hashed, or None if there is no completed run."""
        d = self.run_dir(sha)
        rp = os.path.join(d, "report.json")
        if not os.path.lexists(rp):
            return None
        try:
            rep = json.loads(MI._read_regular(rp, MI.MAX_CALIBRATION_BYTES).decode("utf-8"))
            for name, h in rep["outputs"].items():
                if sha256_bytes(MI._read_regular(os.path.join(d, name), MI.MAX_MANIFEST_BYTES)) != h:
                    raise ValueError(name)
        except (OSError, ValueError, KeyError, TypeError) as ex:
            raise Refusal("STATE_INTEGRITY", f"stored DEV run {sha[:12]}… failed its check ({ex})")
        return rep


def _base(command: str, now: datetime, **kw) -> Dict[str, Any]:
    return {"command": command, "now": iso(now), "label": LABEL, **kw}


def run(config_folder: str, intake_state: str, calibration_state: str, state_dir: Optional[str] = None,
        now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or utcnow()
    st = DevState(state_dir)
    os.makedirs(st.dir, exist_ok=True)
    with held_lock(st.lock_path):
        raw, cfg, P = read_config_folder(config_folder)
        csha = sha256_bytes(raw) if raw is not None else None
        base = _base("run", now, config_sha256=csha)
        if not P:
            P += check_config(cfg)
        if P:
            return {**base, "status": "REJECTED", "exit_code": EXIT_REJECTED, "problems": _sorted(P)}
        rep = st.stored(csha)
        if rep is not None:
            if PC.source_hashes(SOURCES) != rep["source_sha256"]:
                raise Refusal("METHOD_SOURCE_CHANGED", "the DEV method sources differ from the stored run")
            if current_inputs(cfg, csha, intake_state, calibration_state) != rep["inputs"]:
                raise Refusal("INPUT_CHANGED", "the intake series or the calibration changed since this configuration "
                              "was run; the stored run no longer matches its inputs")
            return {**base, "status": "ALREADY_COMPUTED", "exit_code": EXIT_OK, "problems": [],
                    "run_dir": st.run_dir(csha), "power_inputs": rep["power_inputs"]}
        t0 = time.monotonic()
        P, costs = load_costs(cfg, calibration_state)
        if P:
            return {**base, "status": "REJECTED", "exit_code": EXIT_REJECTED, "problems": P}
        P, files, inputs, reader = compute(cfg, raw, intake_state, costs, t0)
        if P:
            return {**base, "status": "REJECTED", "exit_code": EXIT_REJECTED, "problems": P}
        reader.confirm()                       # the intake ledger is unchanged and still verifies
        if load_costs(cfg, calibration_state)[1] != costs:
            raise Refusal("STATE_CHANGED", "the calibration changed during this command; nothing was written")
        d = st.run_dir(csha)
        for name, data in sorted(files.items()):
            st._put(os.path.join(d, name), data)
        est = json.loads(files["dev_estimate.json"].decode("utf-8"))
        report = {"schema": "of2.dev_run.v1", "config_sha256": csha, "mode": cfg["mode"], "inputs": inputs,
                  "inputs_sha256": sha_obj(inputs), "source_sha256": est["source_sha256"],
                  "outputs": {k: sha256_bytes(v) for k, v in sorted(files.items())},
                  "power_inputs": est["power_inputs"], "computed_at": iso(now), "label": LABEL,
                  **{k: False for k in FLAGS_FALSE}}
        st._put(os.path.join(d, "report.json"), MI._json_bytes(report))
        return {**base, "status": "COMPUTED", "exit_code": EXIT_OK, "problems": [], "run_dir": d,
                "power_inputs": est["power_inputs"], "candidates": est["candidates"], "clusters": est["clusters"],
                "windows": [{k: w[k] for k in ("id", "eval", "n_bars", "narrow_size", "broad_size")}
                            for w in est["windows"]]}


def verify(config_sha: str, intake_state: str, calibration_state: str, state_dir: Optional[str] = None,
           now: Optional[datetime] = None) -> Dict[str, Any]:
    """Read-only: re-hash the stored run, recompute it from the intake and calibration, compare byte for byte."""
    now = now or utcnow()
    st = DevState(state_dir)
    base = _base("verify", now, config_sha256=config_sha)
    if not isinstance(config_sha, str) or not MI.HEX64_RE.fullmatch(config_sha):
        return {**base, "status": "REJECTED", "exit_code": EXIT_REJECTED,
                "problems": [_p("NOT_COMPUTED", "not a configuration SHA-256")]}
    rep = st.stored(config_sha)
    if rep is None:
        return {**base, "status": "REJECTED", "exit_code": EXIT_REJECTED,
                "problems": [_p("NOT_COMPUTED", "no stored DEV run has this configuration SHA-256")]}
    if PC.source_hashes(SOURCES) != rep["source_sha256"]:
        raise Refusal("METHOD_SOURCE_CHANGED", "the DEV method sources differ from the stored run")
    d = st.run_dir(config_sha)
    raw = MI._read_regular(os.path.join(d, CONFIG_NAME), MI.MAX_CALIBRATION_BYTES)
    cfg = MI._strict_json(raw)
    P, costs = load_costs(cfg, calibration_state)
    if P:
        raise Refusal("INPUT_CHANGED", "the pinned calibration no longer resolves: " + "; ".join(p["code"] for p in P))
    P, files, inputs, reader = compute(cfg, raw, intake_state, costs, time.monotonic())
    if P or inputs != rep["inputs"]:
        raise Refusal("INPUT_CHANGED", "the inputs differ from the stored run"
                      + (": " + "; ".join(sorted({p["code"] for p in P})) if P else ""))
    reader.confirm()
    bad = [n for n, data in sorted(files.items()) if sha256_bytes(data) != rep["outputs"].get(n)]
    if bad:
        raise Refusal("OUTPUT_MISMATCH", f"recomputed outputs differ from the stored run: {', '.join(bad)}")
    return {**base, "status": "VERIFIED", "exit_code": EXIT_OK, "problems": [], "run_dir": d,
            "outputs": rep["outputs"], "power_inputs": rep["power_inputs"]}


def status(state_dir: Optional[str] = None, now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or utcnow()
    st = DevState(state_dir)
    out = _base("status", now, state_dir=st.dir, real_dev_runs=REAL_DEV_RUNS)
    runs = {}
    root = os.path.join(st.dir, "runs")
    try:
        for sha in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            rep = st.stored(sha)
            runs[sha] = {"complete": rep is not None, "mode": rep["mode"] if rep else None,
                         "power_inputs": rep["power_inputs"] if rep else None}
    except Refusal as r:
        return {**out, "status": "INTEGRITY_FAILURE", "exit_code": EXIT_REFUSED, "problems": [_p(r.code, r.detail)]}
    return {**out, "status": "OK", "exit_code": EXIT_OK, "problems": [], "runs": runs}


def main(argv: Optional[List[str]] = None) -> int:
    ap = MI._Parser(prog="python -m core.dev_estimate", description=__doc__.split("\n")[0])
    ap.add_argument("--state-dir", default=None, help="DEV state folder (default state/dev_estimate)")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("run", help="compute a DEV estimate for a configuration (once)")
    p.add_argument("--config", required=True, help="folder holding DEV_CONFIG.json")
    p.add_argument("--intake-state", required=True)
    p.add_argument("--calibration-state", required=True)
    p = sub.add_parser("verify", help="recompute a stored DEV run and compare (read-only)")
    p.add_argument("--run", required=True, help="the configuration's SHA-256")
    p.add_argument("--intake-state", required=True)
    p.add_argument("--calibration-state", required=True)
    sub.add_parser("status", help="stored DEV runs (read-only)")
    a = ap.parse_args(argv)
    if not a.cmd:
        ap.error("a command is required")
    try:
        if a.cmd == "run":
            out = run(a.config, a.intake_state, a.calibration_state, a.state_dir)
        elif a.cmd == "verify":
            out = verify(a.run, a.intake_state, a.calibration_state, a.state_dir)
        else:
            out = status(a.state_dir)
    except Refusal as r:
        out = {"command": a.cmd, "status": "REFUSED", "exit_code": EXIT_REFUSED, "problems": [_p(r.code, r.detail)],
               "label": LABEL}
    except StoreBusy as e:
        out = {"command": a.cmd, "status": "REFUSED", "exit_code": EXIT_REFUSED, "problems": [_p("BUSY", str(e))],
               "label": LABEL}
    print(json.dumps(out, indent=1, sort_keys=True))
    return out["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
