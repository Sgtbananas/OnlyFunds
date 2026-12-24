"""Independent verifier for the synthetic 5-10 versus up-to-50-pair comparison (research-only, offline).

**What it verifies:** one registered comparison plan, its two arm outcomes and its paired evaluation, as written by
the synthetic comparison harness. Every number is recomputed from the pinned inputs. Recorded values are claims to
check, never inputs.

**Independence:**
- It imports neither the harness nor the RL2 statistics package (``core/stats``). It is a second implementation of
  the declared rules (the plan's registered configuration) and of the statistics (circular block bootstrap, Holm,
  deflated Sharpe, power), written from their declarations.
- **Inputs it trusts:**
  - the raw files of the pinned RL1 datasets, read with its own parser and fingerprinted again;
  - the registered plan, after re-verifying the register's hash chain line by line;
  - optionally, an **external anchor**: the plan's content hash recorded somewhere else (``--expect-plan-sha256``).
    A self-hashed register can be rewritten consistently by anyone who can write to it, so only an anchor kept
    elsewhere detects a fully consistent forgery.
- **Reused primitives only:** canonical JSON, SHA-256, chain digests, write-once and the halt flag (RL0), the bar
  interval table (RL1) and the git status helper.

**Checks** (all are recorded; any failure rejects the plan):
1. **State and register:** no integrity halt; the register chain verifies; the plan's content hash is recomputed (and
   matches the anchor, when given).
2. **Labels:** the plan, outcomes and evaluation are research-only, synthetic and ineligible for profitability claims,
   confirmatory evidence and promotion.
3. **Rules:** the registered configuration uses only rules this verifier implements, with explicit positive costs.
4. **Holdout:** the minimum held-out length is recomputed from the plan's explicit power parameters. The plan is
   rejected if its holdout is shorter, if planning used fewer tests than the declared family, or if the primary
   (two-sided) test was planned one-sided.
5. **Pinned data:** each dataset's files re-hash to the pinned fingerprint; the role is SYNTHETIC (any other role is
   refused until the real-data gates are decided); bars are contiguous and inside the declared window; the declared
   pair metadata equals the plan's.
6. **Point-in-time universe:** the screen is recomputed from bars before the window only and must equal the
   registered ranking and exclusions; both arms must be prefixes of that one ranking (narrow 5-10, broad more than
   narrow and at most 50).
7. **Common window and rules:** both outcomes carry the plan's configuration hash and identical bar times, equal to
   the declared window.
8. **Net P&L and costs:** each arm (and its 2x cost stress and buy-and-hold baseline) is re-simulated. Net, gross,
   cost, exposure, cluster and beta series and every metric must match. Costs are also checked directly: net equals
   gross minus cost, and every traded bar costs more than zero.
9. **Paired results:** the population (as of the evaluation), the paired circular block bootstrap, Holm, deflated
   Sharpe, achieved power and every label are recomputed and must match ``evaluation.json``.

**No promotion and no real data:** every record is synthetic and ineligible. ``promotion_decision`` always refuses.
Non-synthetic datasets are refused.

Command line (manual; read-only apart from the write-once verification record):

    python -m core.comparison_verifier --state-dir DIR verify --plan PLAN_ID [--expect-plan-sha256 HEX]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from statistics import NormalDist
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core import provenance as PV  # noqa: E402  (read-only reuse of the existing git helper)
from core.research_engine import datasource as DS  # noqa: E402  (bar interval table only)
from core.research_engine import orchestrator as O  # noqa: E402  (halt flag and exit codes only)
from core.research_engine.jobs import (GENESIS, OutputExists, canonical, digest_line, parse_iso,  # noqa: E402
                                       sha256_bytes, shadow_task, write_once_bytes)

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CMP_DIR, REGISTER_FILE, VERIFY_DIR = "comparison", "register.jsonl", "comparison_verification"
PLAN_RE = re.compile(r"^cmp\.[a-z0-9][a-z0-9._-]{0,90}$")
SYNTHETIC_ID_RE = re.compile(r"^synthetic\.[a-z0-9][a-z0-9._-]{0,80}$")
ARMS = ("narrow", "broad")
NARROW_RANGE, BROAD_MAX = (5, 10), 50
REL_TOL, ABS_TOL = 1e-9, 1e-12
EULER_GAMMA = 0.5772156649015329
_N = NormalDist()
EXIT_VERIFIED, EXIT_NOT_VERIFIED = 0, 2
EVIDENCE = ("RESEARCH-ONLY VERIFICATION OF A SYNTHETIC COMPARISON: harness mechanics only. Ineligible for any "
            "profitability or performance claim, for confirmatory evidence and for promotion.")
PROMOTION_REFUSAL = "Synthetic comparison results can never be promoted; this verifier checks mechanics only."
FLAGS_FALSE = ("eligible_for_profitability_claims", "eligible_for_promotion", "confirmatory_eligible")
# Undecided here, and refused in code until each is decided (see the batch report for the proposed bundle).
REAL_DATA_GATES = {
    "venue_and_cost_basis": "E0 / CF-7",
    "confirmatory_start_and_data_policy": "D-24 / D-16",
    "public_data_source": "D-14 (ext.) / D-21",
    "power_parameters": "real sd of the paired difference, from development data only",
    "universe_rules": "stable and blacklisted pairs, thresholds, clusters, delisting prices",
    "budgets_and_random_timing_controls": "D-26 / D-25",
    "promotion": "D-20",
    "scheduling": "D-17",
}
# The rules this verifier implements. A registered configuration that declares anything else is not verifiable.
IMPLEMENTED = {
    "schema": 1,
    "signal": {"family": "momentum_sign", "long_only": True},
    "test_family": ["broad_vs_narrow", "broad_vs_baseline", "narrow_vs_baseline"],
}


class ValidationFailure(Exception):
    """A structural failure: the remaining checks cannot run."""


# ------------------------------------------------------------------------------------- small helpers
def sha_obj(obj) -> str:
    return sha256_bytes(canonical(obj).encode())


def fsum(a) -> float:
    return math.fsum(np.asarray(a, dtype=float).ravel().tolist())


def mismatches(recorded, mine, path: str = "") -> List[str]:
    """Paths where ``recorded`` differs from ``mine`` (numbers within REL_TOL / ABS_TOL)."""
    if isinstance(recorded, dict) and isinstance(mine, dict):
        if recorded.keys() != mine.keys():
            return [f"{path or '.'}: keys {sorted(set(recorded) ^ set(mine))}"]
        return [p for k in sorted(mine) for p in mismatches(recorded[k], mine[k], f"{path}.{k}")]
    if isinstance(recorded, (list, tuple)) and isinstance(mine, (list, tuple)):
        if len(recorded) != len(mine):
            return [f"{path}: length {len(recorded)} != {len(mine)}"]
        bad = [i for i, (a, b) in enumerate(zip(recorded, mine)) if mismatches(a, b)]
        return [f"{path}[{bad[0]}] (+{len(bad) - 1} more)"] if bad else []
    num = (int, float)
    if isinstance(recorded, bool) or isinstance(mine, bool) or \
            not (isinstance(recorded, num) and isinstance(mine, num)):
        return [] if recorded == mine else [path]
    return [] if math.isclose(float(recorded), float(mine), rel_tol=REL_TOL, abs_tol=ABS_TOL) else [path]


def promotion_decision(_record: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Always refuses: synthetic results are never promotable, whatever the verification status."""
    return {"allowed": False, "reason": PROMOTION_REFUSAL}


# ------------------------------------------------------------------------------------- register (own replay)
def read_register(root: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """(events, digest of each line), re-verifying the chain from genesis."""
    path = os.path.join(root, CMP_DIR, REGISTER_FILE)
    if not os.path.exists(path):
        raise ValidationFailure("no comparison register")
    lines = open(path, "rb").read().decode("utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    events, digests, prev = [], [], GENESIS
    for i, line in enumerate(lines):
        try:
            e = json.loads(line)
        except ValueError:
            raise ValidationFailure(f"register line {i + 1} unreadable")
        if e.get("prev_sha256") != prev or e.get("seq") != i:
            raise ValidationFailure(f"register chain broken at line {i + 1}")
        prev = digest_line(line)
        events.append(e)
        digests.append(prev)
    return events, digests


def replay(events: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    plans, trials = {}, {}
    for e in events:
        typ = e.get("type")
        if typ == "PLAN_REGISTERED":
            if e["plan_id"] in plans:
                raise ValidationFailure(f"plan {e['plan_id']} registered twice")
            plans[e["plan_id"]] = e
            for arm, tid in e["trial_ids"].items():
                if tid in trials:
                    raise ValidationFailure(f"trial {tid} registered twice")
                trials[tid] = {"plan_id": e["plan_id"], "arm": arm, "registered_at": e["time"], "started_at": None,
                               "result": None}
        elif typ == "ARM_STARTED":
            tr = trials.get(e.get("trial_id"))
            if tr is None or tr["started_at"] is not None:
                raise ValidationFailure(f"invalid ARM_STARTED for {e.get('trial_id')}")
            tr["started_at"] = e["time"]
        elif typ == "ARM_RESULT":
            tr = trials.get(e.get("trial_id"))
            if tr is None or tr["started_at"] is None or tr["result"] is not None:
                raise ValidationFailure(f"invalid ARM_RESULT for {e.get('trial_id')}")
            tr["result"] = e["result"]
        else:
            raise ValidationFailure(f"unknown register event {typ!r}")
    return plans, trials


# ------------------------------------------------------------------------------------- pinned raw data (own reader)
def read_pinned_dataset(root: str, dataset_id: str) -> Dict[str, Any]:
    """Raw RL1 files: declaration, manifest chain, CSV hashes, rows. Only SYNTHETIC datasets are accepted."""
    if not isinstance(dataset_id, str) or not SYNTHETIC_ID_RE.match(dataset_id):
        raise ValidationFailure(f"dataset id {dataset_id!r} is not a synthetic id; real-data verification is not "
                                f"enabled (gates pending: {', '.join(REAL_DATA_GATES.values())})")
    d = os.path.join(root, "datasets", dataset_id)
    try:
        decl_raw = open(os.path.join(d, "dataset.json"), "rb").read()
        decl = json.loads(decl_raw.decode("utf-8"))
        names = os.listdir(d)
    except (OSError, ValueError):
        raise ValidationFailure(f"dataset {dataset_id}: declaration unreadable")
    if decl.get("role") != "SYNTHETIC" or decl.get("synthetic") is not True or \
            decl.get("claims_eligible") is not False or decl.get("confirmatory_eligible") is not False:
        raise ValidationFailure(f"dataset {dataset_id}: role {decl.get('role')!r} is not synthetic and ineligible; "
                                "real-data verification is not enabled")
    seqs = sorted(int(f[4:10]) for f in names if re.match(r"^seg-\d{6}\.manifest\.json$", f))
    if not seqs or seqs != list(range(1, len(seqs) + 1)):
        raise ValidationFailure(f"dataset {dataset_id}: segment manifests missing or misnumbered")
    prev, man_hashes, rows = sha256_bytes(decl_raw), [], []
    for s in seqs:
        mraw = open(os.path.join(d, f"seg-{s:06d}.manifest.json"), "rb").read()
        man = json.loads(mraw.decode("utf-8"))
        if man.get("prev_manifest_sha256") != prev:
            raise ValidationFailure(f"dataset {dataset_id}: manifest chain broken at segment {s}")
        craw = open(os.path.join(d, f"seg-{s:06d}.csv"), "rb").read()
        if sha256_bytes(craw) != man.get("csv_sha256"):
            raise ValidationFailure(f"dataset {dataset_id}: segment {s} does not match its hash")
        lines = craw.decode("ascii").split("\n")
        if lines[0] != "created_at,open,high,low,close,volume" or lines[-1] != "":
            raise ValidationFailure(f"dataset {dataset_id}: segment {s} format")
        for line in lines[1:-1]:
            p = line.split(",")
            rows.append((int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])))
        prev = sha256_bytes(mraw)
        man_hashes.append(prev)
    fp = sha256_bytes(canonical({"declaration_sha256": sha256_bytes(decl_raw), "segments": man_hashes}).encode())
    a = np.array(rows, dtype=float) if rows else np.zeros((0, 6))
    times = np.array([r[0] for r in rows], dtype=np.int64)
    o, h, lo, c, v = a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5]
    if not rows or not (np.isfinite(a[:, 1:]).all() and (c > 0).all() and (o > 0).all() and (v >= 0).all()
                        and (h >= np.maximum(o, c)).all() and (lo <= np.minimum(o, c)).all()):
        raise ValidationFailure(f"dataset {dataset_id}: bars are empty or not valid OHLCV")
    step = decl.get("step_ms")
    if times.size > 1 and not (np.diff(times) == step).all():
        raise ValidationFailure(f"dataset {dataset_id}: bars are not contiguous at the declared interval")
    return {"times": times, "close": c, "volume": v, "fingerprint": fp, "declaration": decl}


def build_panel(root: str, plan: Dict[str, Any]) -> Dict[str, Any]:
    win = plan["window"]
    step = DS.INTERVAL_MS[plan["panel"]["interval"]]
    start, total = win["start_index"], win["total_bars"]
    epoch = win["start_ms"] - start * step
    symbols = sorted(plan["datasets"])
    members = {m["symbol"]: m for m in plan["members"]}
    if set(members) != set(symbols) or len(members) != len(plan["members"]):
        raise ValidationFailure("plan members and pinned datasets do not list the same pairs")
    close = np.full((total, len(symbols)), np.nan)
    qvol = np.full((total, len(symbols)), np.nan)
    for j, sym in enumerate(symbols):
        pin = plan["datasets"][sym]
        ds = read_pinned_dataset(root, pin["dataset_id"])
        if ds["fingerprint"] != pin["fingerprint"]:
            raise ValidationFailure(f"{pin['dataset_id']}: files do not match the pinned fingerprint")
        decl = ds["declaration"]
        if decl.get("symbol") != sym or decl.get("step_ms") != step or decl["source"].get("member") != members[sym]:
            raise ValidationFailure(f"{pin['dataset_id']}: declaration does not describe the plan's pair {sym}")
        off = ds["times"] - epoch
        if (off % step != 0).any() or off.min() < 0 or off.max() >= total * step:
            raise ValidationFailure(f"{pin['dataset_id']}: bars outside the declared window")
        g = off // step
        close[g, j] = ds["close"]
        qvol[g, j] = ds["close"] * ds["volume"]
    return dict(derive(close, qvol), symbols=symbols, clusters=np.array([members[s]["cluster"] for s in symbols]),
                step=step, epoch=epoch)


def derive(close: np.ndarray, qvol: np.ndarray) -> Dict[str, np.ndarray]:
    """One-bar returns (row g uses rows g-1 and g) and the equal-weight market proxy (row g uses row g only)."""
    prev = np.vstack([np.full((1, close.shape[1]), np.nan), close[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = close / prev - 1.0
    mkt = np.full(close.shape[0], np.nan)
    for g in range(close.shape[0]):
        row = ret[g][np.isfinite(ret[g])]
        if row.size:
            mkt[g] = fsum(row) / row.size
    return {"close": close, "qvol": qvol, "ret": ret, "mkt": mkt}


# ------------------------------------------------------------------------------------- point-in-time screen
def screen(close: np.ndarray, qvol: np.ndarray, symbols: List[str], clusters, sc: Dict[str, Any]) -> Dict[str, Any]:
    """Ranking and exclusions from the given rows only (the caller passes the rows before the window)."""
    at, lb = close.shape[0], sc["volume_lookback_bars"]
    ranking, excluded = [], {}
    for j, sym in enumerate(symbols):
        rows = np.flatnonzero(np.isfinite(close[:, j]))
        if sym in sc["excluded_symbols"]:
            excluded[sym] = "declared"
        elif rows.size == 0:
            excluded[sym] = "not_listed"
        elif at - rows[0] < sc["min_listing_age_bars"]:
            excluded[sym] = "too_young"
        elif rows[-1] != at - 1:
            excluded[sym] = "no_last_bar"
        else:
            q = qvol[max(0, at - lb):at, j]
            med = float(np.median(q[np.isfinite(q)]))
            if not med >= sc["min_median_quote_volume"]:
                excluded[sym] = "illiquid"
            else:
                ranking.append({"symbol": sym, "median_quote_volume": round(med, 2), "cluster": int(clusters[j])})
    ranking.sort(key=lambda r: (-r["median_quote_volume"], r["symbol"]))
    return {"at_index": at, "volume_lookback_bars": lb, "ranking": ranking, "excluded": excluded}


_REASON_PREFIX = (("excluded by", "declared"), ("not listed", "not_listed"), ("listed ", "too_young"),
                  ("no bar", "no_last_bar"), ("trailing median", "illiquid"))


def _reason_code(text: str) -> str:
    return next((code for pre, code in _REASON_PREFIX if str(text).startswith(pre)), f"unknown:{text}")


# ------------------------------------------------------------------------------------- rules, re-implemented
def _tier(adv: np.ndarray, tiers) -> np.ndarray:
    """Index of the first tier (thresholds descending) whose threshold the trailing volume reaches."""
    idx = np.full(adv.shape, len(tiers) - 1)
    for k in range(len(tiers) - 1, -1, -1):
        idx = np.where(adv >= tiers[k][0], k, idx)
    return idx


def _side_cost(trade, equity, adv, costs) -> np.ndarray:
    hs = np.array([t[1] for t in costs["half_spread_tiers"]], dtype=float)[_tier(adv, costs["half_spread_tiers"])]
    with np.errstate(divide="ignore", invalid="ignore"):
        part = np.where(adv > 0, trade * equity / np.where(adv > 0, adv, 1.0), 1.0)
    return costs["fee_per_side"] + hs + costs["impact_coef"] * np.sqrt(part)


def targets(p: Dict[str, Any], cols: np.ndarray, start: int, end: int, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Target weights for bars start..end-1. Bar t uses rows before t only (plus whether bar t exists, which is how a
    delisting becomes known). Independent of equity, so the 1x and 2x cost paths share them."""
    risk, sc, lbk = cfg["risk"], cfg["screen"], cfg["signal"]["lookback"]
    close, qvol, ret, mkt = p["close"], p["qvol"], p["ret"], p["mkt"]
    m = cols.size
    clusters = p["clusters"][cols]
    slot = min(risk["max_weight_per_pair"], risk["gross_cap"] / m)
    lb_b, lb_v = risk["beta_lookback_bars"], sc["volume_lookback_bars"]
    active = np.ones(m, dtype=bool)
    out = []
    for t in range(start, end):
        past = ret[t - lbk:t, cols]
        want = active & np.isfinite(close[t - 1, cols]) & np.isfinite(past).all(0)
        want &= np.where(np.isfinite(past), past, 0.0).sum(0) > 0
        w = np.where(want, slot, 0.0)
        for k in sorted(set(clusters.tolist())):
            s = fsum(w[clusters == k])
            if s > risk["cluster_cap"]:
                w[clusters == k] = w[clusters == k] * (risk["cluster_cap"] / s)
        y, x = ret[t - lb_b:t, cols], mkt[t - lb_b:t]
        beta = np.ones(m)
        for j in range(m):  # least-squares slope on the rows where both returns exist
            ok = np.isfinite(y[:, j]) & np.isfinite(x)
            n = int(ok.sum())
            if n >= risk["beta_min_obs"]:
                dx = x[ok] - fsum(x[ok]) / n
                dy = y[ok, j] - fsum(y[ok, j]) / n
                sxx = fsum(dx * dx)
                if sxx > 0:
                    beta[j] = fsum(dx * dy) / sxx
        agg = fsum(w * np.maximum(beta, 0.0))
        if agg > risk["beta_cap"]:
            w = w * (risk["beta_cap"] / agg)
        win = qvol[max(0, t - lb_v):t, cols]
        adv = np.array([float(np.median(c[np.isfinite(c)])) if np.isfinite(c).any() else 0.0 for c in win.T])
        gone = active & ~np.isfinite(close[t, cols])
        active = active & ~gone
        out.append({"w": w, "beta": beta, "adv": adv, "gone": gone})
    return out


def _eff_positions(p, held_cols: np.ndarray, t: int, ex: Dict[str, Any]) -> Optional[float]:
    """Participation ratio of the trailing correlations among the pairs actually held."""
    if held_cols.size < 2:
        return float(held_cols.size)
    rr = p["ret"][t - ex["corr_lookback_bars"]:t][:, held_cols]
    rr = rr[np.isfinite(rr).all(1)]
    if rr.shape[0] < ex["corr_min_rows"] or np.any(np.std(rr, 0) == 0):
        return None
    lam = np.linalg.eigvalsh(np.corrcoef(rr.T))
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def equity_path(p, cols, tg, start, end, cfg, mult: float) -> Dict[str, Any]:
    risk, costs, ex = cfg["risk"], cfg["costs"], cfg["exposure"]
    tiers = costs["half_spread_tiers"]
    clusters = p["clusters"][cols]
    h = np.zeros(cols.size)
    equity = float(risk["starting_capital"])
    keys = ("net", "gross", "cost", "exposure", "positions", "max_cluster", "agg_beta", "turnover")
    s = {k: [] for k in keys}
    tier_cost = [0.0] * len(tiers)
    eff, forced, clips, traded_free = [], 0, 0, 0
    for i, t in enumerate(range(start, end)):
        d = tg[i]
        w, adv, gone = d["w"].copy(), d["adv"], d["gone"]
        w[gone] = 0.0
        cap = np.where(adv > 0, risk["max_participation"] * adv / equity, 0.0)
        lim = (w - h > cap) & ~gone
        clips += int(lim.sum())
        w = np.where(lim, h + cap, w)
        trade = np.abs(w - h)
        side = _side_cost(trade, equity, adv, costs) * np.where(gone, costs["delist_exit_multiplier"], 1.0)
        per = trade * side * mult
        r = np.where(w > 0, np.nan_to_num(p["ret"][t, cols]), 0.0)
        gross, c = fsum(w * r), fsum(per)
        drift = w * (1.0 + r)
        ti = _tier(adv, tiers)
        if t == end - 1:  # final exit at the window's last close
            hx = drift / max(1.0 + gross - c, 1e-12)
            px = hx * _side_cost(hx, equity, adv, costs) * mult
            c += fsum(px)
            for k in range(len(tiers)):
                tier_cost[k] += fsum(px[ti == k])
        for k in range(len(tiers)):
            tier_cost[k] += fsum(per[ti == k])
        traded_free += int(fsum(trade) > 0 and not fsum(per) > 0)
        net = gross - c
        forced += int((gone & (h > 0)).sum())
        if i % ex["checkpoint_every_bars"] == 0:
            e = _eff_positions(p, cols[w > 0], t, ex)
            if e is not None:
                eff.append(e)
        s["net"].append(net)
        s["gross"].append(gross)
        s["cost"].append(c)
        s["exposure"].append(fsum(w))
        s["positions"].append(int((w > 0).sum()))
        s["max_cluster"].append(max(fsum(w[clusters == k]) for k in sorted(set(clusters.tolist()))))
        s["agg_beta"].append(fsum(w * np.maximum(d["beta"], 0.0)))
        s["turnover"].append(fsum(trade))
        equity *= 1.0 + net
        h = drift / max(1.0 + net, 1e-12)
    out = {k: np.array(v, dtype=float) for k, v in s.items()}
    out.update(tier_cost=tier_cost, eff=eff, forced=forced, clips=clips, traded_free=traded_free)
    return out


def baseline_path(p, cols, tg, start, end, cfg) -> np.ndarray:
    """Equal-weight buy and hold of the arm's universe: entry at the start, delisting exits, final exit."""
    costs = cfg["costs"]
    equity = float(cfg["risk"]["starting_capital"])
    h = np.zeros(cols.size)
    out = []
    for i, t in enumerate(range(start, end)):
        adv, gone = tg[i]["adv"], tg[i]["gone"]
        w = np.full(cols.size, 1.0 / cols.size) if i == 0 else h.copy()
        w[gone] = 0.0
        trade = np.abs(w - h)
        side = _side_cost(trade, equity, adv, costs) * np.where(gone, costs["delist_exit_multiplier"], 1.0)
        c = fsum(trade * side)
        r = np.where(w > 0, np.nan_to_num(p["ret"][t, cols]), 0.0)
        gross = fsum(w * r)
        drift = w * (1.0 + r)
        if t == end - 1:
            hx = drift / max(1.0 + gross - c, 1e-12)
            c += fsum(hx * _side_cost(hx, equity, adv, costs))
        net = gross - c
        out.append(net)
        equity *= 1.0 + net
        h = drift / max(1.0 + net, 1e-12)
    return np.array(out)


# ------------------------------------------------------------------------------------- statistics, re-implemented
def moments(x: np.ndarray) -> Optional[Dict[str, float]]:
    n = x.size
    if n < 3:
        return None
    mean = fsum(x) / n
    d = x - mean
    sd = math.sqrt(fsum(d * d) / (n - 1))
    if not sd > 0:
        return None
    m2 = fsum(d ** 2) / n
    return {"n_obs": int(n), "sharpe": mean / sd, "skew": fsum(d ** 3) / n / m2 ** 1.5,
            "kurtosis": fsum(d ** 4) / n / m2 ** 2}


def max_drawdown(net: np.ndarray) -> float:
    peak, eq, worst = 1.0, 1.0, 0.0
    for r in net:
        eq *= 1.0 + r
        peak = max(peak, eq)
        worst = max(worst, 1.0 - eq / peak)
    return worst


def circular_bootstrap(v: np.ndarray, block: int, n_boot: int, seed: int) -> Dict[str, float]:
    """Mean of a circular block bootstrap (block starts drawn uniformly, PCG64 default_rng(seed)), 95% percentile
    interval and the conservative one-sided p-value (1 + k) / (n_boot + 1) for mean <= 0."""
    n = v.size
    if not 1 <= block < n:
        raise ValidationFailure("bootstrap block must be shorter than the series")
    k = -(-n // block)
    starts = np.random.default_rng(seed).integers(0, n, size=(n_boot, k))
    cs = np.concatenate([[0.0], np.cumsum(np.concatenate([v, v[:block]]))])
    sums = cs[starts + block] - cs[starts]
    last = n - (k - 1) * block  # the last block is cut so each resample has n observations
    sums[:, -1] = cs[starts[:, -1] + last] - cs[starts[:, -1]]
    means = sums.sum(1) / n
    hits = int((means <= 0).sum())
    return {"mean": fsum(v) / n, "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)), "p_one_sided_le_0": (1 + hits) / (n_boot + 1)}


def holm(p: Dict[str, float]) -> Dict[str, float]:
    out, run = {}, 0.0
    for i, key in enumerate(sorted(p, key=lambda q: p[q])):
        run = max(run, min(1.0, (len(p) - i) * p[key]))
        out[key] = run
    return out


def sr0(n: int, var: float) -> float:
    return math.sqrt(var) * ((1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n) + EULER_GAMMA * _N.inv_cdf(1 - 1 / (n * math.e)))


def dsr(m: Dict[str, float], bench: float) -> Tuple[float, float]:
    q = 1 - m["skew"] * m["sharpe"] + (m["kurtosis"] - 1) / 4 * m["sharpe"] ** 2
    z = (m["sharpe"] - bench) * math.sqrt(m["n_obs"] - 1) / math.sqrt(q)
    return z, _N.cdf(z)


def _z_alpha(alpha: float, two_sided: bool) -> float:
    return _N.inv_cdf(1 - alpha / 2) if two_sided else _N.inv_cdf(1 - alpha)


def min_holdout(params: Dict[str, Any]) -> Dict[str, Any]:
    """Normal approximation with the t correction: n = ((z_a + z_power) * sd_eff / effect)^2 + z_a^2 / 2, rounded up,
    at alpha / family_size and sd * sqrt(variance_inflation)."""
    need = {"effect_per_bar", "sd_per_bar", "alpha", "family_size", "power", "two_sided", "variance_inflation"}
    if not isinstance(params, dict) or set(params) != need:
        raise ValidationFailure(f"power parameters must be exactly {sorted(need)}")
    num = lambda v: not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)  # noqa: E731
    e, sd, a, pw, fam, infl = (params[k] for k in ("effect_per_bar", "sd_per_bar", "alpha", "power", "family_size",
                                                   "variance_inflation"))
    if not (num(e) and e > 0 and num(sd) and sd > 0 and num(a) and 0 < a < 1 and num(pw) and 0 < pw < 1
            and isinstance(fam, int) and not isinstance(fam, bool) and fam >= 1 and num(infl) and infl >= 1
            and isinstance(params["two_sided"], bool)):
        raise ValidationFailure(f"power parameters are not valid: {params}")
    a_test, sd_eff = a / fam, sd * math.sqrt(infl)
    if not pw > a_test:
        raise ValidationFailure("power must exceed the per-test alpha")
    za = _z_alpha(a_test, params["two_sided"])
    n = ((za + _N.inv_cdf(pw)) * sd_eff / e) ** 2 + za ** 2 / 2
    return {"alpha_per_test": a_test, "sd_effective": sd_eff, "min_holdout_bars": int(math.ceil(n - 1e-12))}


# ------------------------------------------------------------------------------------- per-arm recomputation
def recompute_arm(p, plan, arm: str, full: bool = True) -> Dict[str, Any]:
    cfg, win = plan["config"], plan["window"]
    start, end = win["start_index"], win["end_index"]
    cols = np.array([p["symbols"].index(s) for s in plan["arms"][arm]["symbols"]])
    tg = targets(p, cols, start, end, cfg)
    main = equity_path(p, cols, tg, start, end, cfg, 1.0)
    out = {"main": main, "moments": moments(main["net"])}
    if not full:
        return out
    stress = equity_path(p, cols, tg, start, end, cfg, cfg["costs"]["stress_multiplier"])
    base = baseline_path(p, cols, tg, start, end, cfg)
    net, eff = main["net"], main["eff"]
    tiers = cfg["costs"]["half_spread_tiers"]
    mo = out["moments"]
    out.update(stress=stress, baseline=base, metrics={
        "n_bars": int(net.size), "total_net_return": float(np.prod(1.0 + net) - 1.0), "mean_net": fsum(net) / net.size,
        "sd_net": math.sqrt(fsum((net - fsum(net) / net.size) ** 2) / (net.size - 1)), "moments": mo,
        "sharpe_per_bar": None if mo is None else mo["sharpe"], "max_drawdown": max_drawdown(net),
        "total_cost": fsum(main["cost"]),
        "cost_by_tier": {f">= {t[0]:.0f}": c for t, c in zip(tiers, main["tier_cost"])},
        "mean_turnover": fsum(main["turnover"]) / net.size, "mean_exposure": fsum(main["exposure"]) / net.size,
        "mean_positions": fsum(main["positions"]) / net.size, "max_cluster_weight": float(main["max_cluster"].max()),
        "mean_aggregate_beta": fsum(main["agg_beta"]) / net.size, "max_aggregate_beta": float(main["agg_beta"].max()),
        "effective_positions_mean": fsum(eff) / len(eff) if eff else None,
        "effective_positions_min": min(eff) if eff else None,
        "forced_delisting_exits": main["forced"], "participation_clips": main["clips"],
        "baseline_total_return": float(np.prod(1.0 + base) - 1.0), "baseline_mean": fsum(base) / base.size,
        "stress_mean_net": fsum(stress["net"]) / net.size,
        "stress_total_net_return": float(np.prod(1.0 + stress["net"]) - 1.0)})
    return out


# ------------------------------------------------------------------------------------- plan-level checks
def check_rules(cfg: Dict[str, Any]) -> List[str]:
    bad = []
    num = lambda v: not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)  # noqa: E731
    sig, risk, costs, sc, ex, test = (cfg.get(k, {}) for k in ("signal", "risk", "costs", "screen", "exposure",
                                                               "test"))
    if cfg.get("schema") != IMPLEMENTED["schema"]:
        bad.append("configuration schema")
    if any(sig.get(k) != v for k, v in IMPLEMENTED["signal"].items()) or not (
            isinstance(sig.get("lookback"), int) and sig["lookback"] >= 1):
        bad.append("signal is not long-only momentum_sign with an integer lookback")
    if sorted(test.get("family", [])) != sorted(IMPLEMENTED["test_family"]):
        bad.append("test family is not the declared 3-test family")
    for k in ("gross_cap", "max_weight_per_pair", "cluster_cap", "beta_cap", "max_participation"):
        if not (num(risk.get(k)) and 0 < risk[k] <= 1):
            bad.append(f"risk.{k} must be in (0, 1]")
    if not (num(risk.get("starting_capital")) and risk["starting_capital"] > 0):
        bad.append("risk.starting_capital must be positive")
    for k in ("beta_lookback_bars", "beta_min_obs"):
        if not (isinstance(risk.get(k), int) and risk[k] >= 2):
            bad.append(f"risk.{k} must be an integer of at least 2")
    tiers = costs.get("half_spread_tiers")
    if not (isinstance(tiers, list) and tiers and all(len(t) == 2 and num(t[0]) and num(t[1]) and t[1] > 0
                                                      for t in tiers)
            and all(tiers[i][0] > tiers[i + 1][0] for i in range(len(tiers) - 1)) and tiers[-1][0] == 0):
        bad.append("costs.half_spread_tiers must be explicit, positive and descending to a 0 threshold")
    for k in ("fee_per_side", "impact_coef"):
        if not (num(costs.get(k)) and costs[k] > 0):
            bad.append(f"costs.{k} must be explicit and positive")
    for k in ("delist_exit_multiplier", "stress_multiplier"):
        if not (num(costs.get(k)) and costs[k] >= 1):
            bad.append(f"costs.{k} must be at least 1")
    if not str(costs.get("status", "")).startswith("SIMULATED_UNCALIBRATED"):
        bad.append("cost status must say SIMULATED_UNCALIBRATED (no venue is decided)")
    for k in ("volume_lookback_bars", "min_listing_age_bars"):
        if not (isinstance(sc.get(k), int) and sc[k] >= 1):
            bad.append(f"screen.{k}")
    for k in ("checkpoint_every_bars", "corr_lookback_bars", "corr_min_rows"):
        if not (isinstance(ex.get(k), int) and ex[k] >= 1):
            bad.append(f"exposure.{k}")
    b = test.get("bootstrap", {})
    if not all(isinstance(b.get(k), int) and b[k] >= 1 for k in ("block_bars", "n_boot", "seed")):
        bad.append("test.bootstrap needs integer block_bars, n_boot and seed")
    return bad


def check_window(plan: Dict[str, Any]) -> List[str]:
    w, cfg = plan["window"], plan["config"]
    step = DS.INTERVAL_MS.get(plan["panel"].get("interval"))
    bad = []
    if step is None:
        return ["unknown bar interval"]
    s, e, total = w["start_index"], w["end_index"], w["total_bars"]
    if not (w["warmup_bars"] == s == cfg["window"]["warmup_bars"] and e == total and w["holdout_bars"] == e - s > 1):
        bad.append("window indices are inconsistent (warm-up, start, end, holdout)")
    if w["end_ms"] - w["start_ms"] != (e - 1 - s) * step:
        bad.append("window times do not match its bar count")
    need = max(cfg["screen"]["volume_lookback_bars"], cfg["screen"]["min_listing_age_bars"],
               cfg["risk"]["beta_lookback_bars"], cfg["exposure"]["corr_lookback_bars"], cfg["signal"]["lookback"])
    if s < need:
        bad.append(f"warm-up {s} bars is shorter than the longest lookback {need}")
    if plan["screen"].get("at_index") != s:
        bad.append("the screen was not taken at the window start")
    return bad


def check_power(plan: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    pw, cfg = plan["power"], plan["config"]
    mine = min_holdout(pw["params"])
    bad = mismatches({k: pw[k] for k in mine}, mine)
    bad = [f"recorded power plan differs from the recomputation at {b}" for b in bad]
    fam = len(cfg["test"]["family"])
    if pw["params"]["family_size"] < fam:
        bad.append(f"power planned for {pw['params']['family_size']} test(s); the declared family has {fam}")
    if pw["params"]["two_sided"] is not True:
        bad.append("the primary test is two-sided but the holdout was planned one-sided")
    if plan["window"]["holdout_bars"] < mine["min_holdout_bars"]:
        bad.append(f"holdout {plan['window']['holdout_bars']} bars is below the recomputed minimum "
                   f"{mine['min_holdout_bars']}")
    return bad, mine


def check_flags(rec: Dict[str, Any], what: str) -> List[str]:
    bad = [f"{what} claims {k}" for k in FLAGS_FALSE if rec.get(k) is not False]
    if rec.get("research_only") is not True or rec.get("synthetic") is not True:
        bad.append(f"{what} is not marked research-only and synthetic")
    return bad


def read_sealed(path: str) -> Dict[str, Any]:
    try:
        rec = json.loads(open(path, "rb").read().decode("utf-8"))
    except (OSError, ValueError):
        raise ValidationFailure(f"{os.path.basename(path)} unreadable")
    body = {k: v for k, v in rec.items() if k != "outcome_sha256"}
    if rec.get("outcome_sha256") != sha_obj(body):
        raise ValidationFailure(f"{os.path.basename(path)}: seal does not match its content")
    if rec.get("status") == "ACCEPTED" and rec.get("series_sha256") != sha_obj(rec.get("series")):
        raise ValidationFailure(f"{os.path.basename(path)}: series hash does not match")
    return rec


# ------------------------------------------------------------------------------------- the verification
def _verify(root: str, plan_id: str, expect_plan_sha256: Optional[str]) -> Tuple[str, Dict[str, Any]]:
    checks: Dict[str, List[str]] = {}

    def check(name: str, problems: List[str]) -> None:
        checks.setdefault(name, []).extend(problems)

    if O.halt_state(root) is not None:
        raise ValidationFailure("the research engine is under an integrity halt")
    events, digests = read_register(root)
    plans, trials = replay(events)
    if plan_id not in plans:
        raise ValidationFailure(f"plan {plan_id} is not registered")
    entry = plans[plan_id]
    plan, ids = entry["plan"], entry["trial_ids"]
    if sha_obj(plan) != entry["content_hash"]:
        raise ValidationFailure("the registered plan does not match its content hash")
    if expect_plan_sha256 is not None and expect_plan_sha256 != entry["content_hash"]:
        raise ValidationFailure("the plan's content hash does not match the external anchor")
    if set(ids) != set(ARMS):
        raise ValidationFailure("the plan does not register exactly one narrow and one broad arm")
    check("labels_ineligible", check_flags(plan, "plan") + [f"registration claims {k}" for k in (
        "confirmatory_eligible", "claims_eligible") if entry.get(k) is not False])
    cfg = plan["config"]
    rules = check_rules(cfg)
    if rules:
        raise ValidationFailure(f"configuration uses rules this verifier does not implement: {rules}")
    check("common_rules", [] if plan.get("config_sha256") == sha_obj(cfg) else ["config hash does not match"])
    power_bad, power = check_power(plan)
    check("holdout_adequate", power_bad)
    check("window", check_window(plan))
    if checks["holdout_adequate"] or checks["window"]:
        raise ValidationFailure("; ".join(checks["holdout_adequate"] + checks["window"]))

    p = build_panel(root, plan)
    start, end = plan["window"]["start_index"], plan["window"]["end_index"]
    mine_scr = screen(p["close"][:start], p["qvol"][:start], p["symbols"], p["clusters"], cfg["screen"])
    reg_scr = plan["screen"]
    scr_bad = []
    if reg_scr.get("ranking") != mine_scr["ranking"]:
        scr_bad.append("ranking differs from the recomputation on bars before the window")
    if {k: _reason_code(v) for k, v in reg_scr.get("excluded", {}).items()} != mine_scr["excluded"]:
        scr_bad.append("exclusions differ from the recomputation")
    if reg_scr.get("volume_lookback_bars") != mine_scr["volume_lookback_bars"]:
        scr_bad.append("volume lookback differs")
    check("point_in_time_screen", scr_bad)
    ranked = [r["symbol"] for r in mine_scr["ranking"]]
    arms_bad = []
    nar, brd = plan["arms"]["narrow"], plan["arms"]["broad"]
    if not (NARROW_RANGE[0] <= nar["size"] <= NARROW_RANGE[1] and nar["size"] < brd["size_requested"] <= BROAD_MAX):
        arms_bad.append("arm sizes are outside narrow 5-10 / broad more than narrow and at most 50")
    if len(ranked) <= nar["size"]:
        arms_bad.append("too few eligible pairs for two different arms")
    if nar["symbols"] != ranked[:nar["size"]] or brd["symbols"] != ranked[:brd["size_requested"]] or \
            brd["size"] != len(brd["symbols"]):
        arms_bad.append("arms are not the top of the one point-in-time ranking")
    check("arms_from_one_ranking", arms_bad)

    ev_path = os.path.join(root, CMP_DIR, plan_id, "evaluation.json")
    if not os.path.exists(ev_path):
        return "NOT_VERIFIED_NO_EVALUATION", {"checks": checks}
    ev = json.load(open(ev_path, encoding="utf-8"))
    check("labels_ineligible", check_flags(ev, "evaluation"))
    if "refused" not in str(ev.get("promotion", "")):
        check("labels_ineligible", ["evaluation does not refuse promotion"])
    if ev.get("status") != "EVALUATED":
        return "NOT_VERIFIED_INCOMPLETE", {"checks": checks, "evaluation_status": ev.get("status"),
                                           "rejected": ev.get("rejected")}

    outcomes = {}
    for arm in ARMS:
        tid = ids[arm]
        o = read_sealed(os.path.join(root, CMP_DIR, plan_id, f"{tid}.outcome.json"))
        check("labels_ineligible", check_flags(o, f"{arm} outcome"))
        check("outcomes_match_plan", [f"{arm} outcome {key} is {o.get(key)!r}, expected {want!r}" for key, want in (
            ("trial_id", tid), ("plan_id", plan_id), ("arm", arm), ("status", "ACCEPTED"),
            ("plan_content_sha256", entry["content_hash"])) if o.get(key) != want])
        check("common_rules", [] if o.get("config_sha256") == plan["config_sha256"] else
              [f"{arm} outcome was not produced under the plan's configuration"])
        outcomes[arm] = o
    times = [p["epoch"] + g * p["step"] for g in range(start, end)]
    check("common_window", [f"{a} bars differ from the declared window" for a in ARMS
                            if outcomes[a]["series"]["open_ms"] != times])
    order_bad = []
    for arm in ARMS:
        tr = trials[ids[arm]]
        reg, st = parse_iso(tr["registered_at"]), parse_iso(tr["started_at"])
        if reg is None or st is None or st < reg:
            order_bad.append(f"{ids[arm]} was not started after its registration")
    check("registered_before_execution", order_bad)

    # ---- every arm re-simulated from the pinned bars
    rec = {arm: recompute_arm(p, plan, arm) for arm in ARMS}
    for arm in ARMS:
        r, s, o = rec[arm], outcomes[arm]["series"], outcomes[arm]
        m = r["main"]
        check("net_pnl", [f"{arm}: {x}" for x in mismatches({k: s[k] for k in ("net", "gross")},
                                                            {"net": m["net"].tolist(), "gross": m["gross"].tolist()})])
        cost_bad = [f"{arm}: {x}" for x in mismatches(
            {"cost": s["cost"], "net_stress": s["net_stress"]},
            {"cost": m["cost"].tolist(), "net_stress": r["stress"]["net"].tolist()})]
        if mismatches((np.array(s["gross"]) - np.array(s["cost"])).tolist(), s["net"]):
            cost_bad.append(f"{arm}: recorded net is not gross minus cost")
        if m["traded_free"]:
            cost_bad.append(f"{arm}: {m['traded_free']} traded bar(s) carry no cost")
        if not fsum(m["cost"]) > 0:
            cost_bad.append(f"{arm}: no transaction cost at all")
        check("transaction_costs", cost_bad)
        check("baseline", [f"{arm}: {x}" for x in mismatches(s["baseline"], r["baseline"].tolist())])
        risk = plan["config"]["risk"]
        risk_bad = [f"{arm}: {x}" for x in mismatches({k: s[k] for k in ("exposure", "max_cluster", "agg_beta")},
                                                      {k: m[k].tolist() for k in ("exposure", "max_cluster",
                                                                                  "agg_beta")})]
        for k, cap in (("exposure", risk["gross_cap"]), ("max_cluster", risk["cluster_cap"]),
                       ("agg_beta", risk["beta_cap"])):
            if float(np.max(m[k])) > cap + 1e-12:
                risk_bad.append(f"{arm}: {k} exceeds its cap {cap}")
        check("risk_caps", risk_bad)
        om = dict(o["metrics"])
        eff_keys = ("effective_positions_mean", "effective_positions_min")
        check("effective_positions", [f"{arm}: {x}" for x in mismatches({k: om.pop(k) for k in eff_keys},
                                                                        {k: r["metrics"][k] for k in eff_keys})])
        check("arm_metrics", [f"{arm}: {x}" for x in mismatches(om, {k: v for k, v in r["metrics"].items()
                                                                     if k not in eff_keys})])

    # ---- the population as of the evaluation, every member recomputed
    pop = ev.get("population", {})
    head = re.search(r"chain head ([0-9a-f]{16})", str(pop.get("source", "")))
    cut = [i for i, dg in enumerate(digests) if head and dg[:16] == head.group(1)]
    pop_bad = []
    if len(cut) != 1:  # e.g. the register was rewritten after the evaluation; check against the whole register
        pop_bad.append("the evaluation's population does not point at one state of this register (rewritten?)")
        cut = [len(events) - 1]
    p_plans, p_trials = replay(events[:cut[0] + 1])
    if ids["narrow"] not in p_trials or ids["broad"] not in p_trials:
        pop_bad.append("the population does not contain this plan's arms")
    missing = sorted(t for t, tr in p_trials.items() if tr["result"] is None)
    if missing:
        pop_bad.append(f"population members without a result: {missing[:4]}")
    counts = re.search(r"(\d+) arms from (\d+) plan", str(pop.get("source", "")))
    if pop.get("n_trials") != len(p_trials) or not counts or \
            (int(counts.group(1)), int(counts.group(2))) != (len(p_trials), len(p_plans)):
        pop_bad.append("population size does not match the register at the evaluation")
    sharpe = {}
    panels = {plan_id: p}
    for tid in sorted(p_trials):
        tr = p_trials[tid]
        if tr["plan_id"] == plan_id:
            mo = rec[tr["arm"]]["moments"]
        else:
            other = p_plans[tr["plan_id"]]["plan"]
            if sha_obj(other) != p_plans[tr["plan_id"]]["content_hash"] or check_rules(other["config"]) or \
                    check_window(other):
                raise ValidationFailure(f"population plan {tr['plan_id']} is not verifiable")
            if tr["plan_id"] not in panels:
                panels[tr["plan_id"]] = build_panel(root, other)
            mo = recompute_arm(panels[tr["plan_id"]], other, tr["arm"], full=False)["moments"]
        o = read_sealed(os.path.join(root, CMP_DIR, tr["plan_id"], f"{tid}.outcome.json"))
        res = tr["result"] or {}
        if mo is None or res.get("outcome_sha256") != o["outcome_sha256"] or res.get("n_obs") != mo["n_obs"] or \
                mismatches(res.get("sharpe_per_bar"), mo["sharpe"]) or \
                mismatches(o["metrics"]["moments"]["sharpe"], mo["sharpe"]):
            pop_bad.append(f"{tid}: registered result differs from the recomputation")
        sharpe[tid] = mo["sharpe"] if mo else float("nan")
    steps = {DS.INTERVAL_MS[pl["plan"]["panel"]["interval"]] for pl in p_plans.values()}
    ppy = 365 * 86_400_000 / steps.pop() if len(steps) == 1 else float("nan")
    body = {"name": pop.get("name"), "source": pop.get("source"), "declared_n": len(p_trials),
            "periods_per_year": float(ppy),
            "sharpe_by_trial": {t: float(p_trials[t]["result"]["sharpe_per_bar"]) for t in sorted(p_trials)
                                if p_trials[t]["result"]}}
    if sha256_bytes(json.dumps(body, sort_keys=True).encode()) != pop.get("fingerprint"):
        pop_bad.append("population fingerprint does not match the register's results")
    check("population", pop_bad)
    srs = np.array([sharpe[t] for t in sorted(sharpe)])
    var = float(np.var(srs, ddof=1)) if srs.size > 1 else float("nan")

    # ---- paired comparison, Holm, DSR and labels
    test, b = cfg["test"], cfg["test"]["bootstrap"]
    boot = lambda v: circular_bootstrap(np.asarray(v, dtype=float), b["block_bars"], b["n_boot"], b["seed"])  # noqa
    diff = rec["broad"]["main"]["net"] - rec["narrow"]["main"]["net"]
    up, down = boot(diff), boot(-diff)
    p_two = min(1.0, 2.0 * min(up["p_one_sided_le_0"], down["p_one_sided_le_0"]))
    stress = boot(rec["broad"]["stress"]["net"] - rec["narrow"]["stress"]["net"])
    vs = {a: boot(rec[a]["main"]["net"] - rec[a]["baseline"]) for a in ARMS}
    adj = holm({"broad_vs_narrow": p_two, **{f"{a}_vs_baseline": vs[a]["p_one_sided_le_0"] for a in ARMS}})
    sd_obs = float(np.std(diff, ddof=1))
    pp = plan["power"]["params"]
    achieved = (_N.cdf(pp["effect_per_bar"] * math.sqrt(diff.size) / sd_obs - _z_alpha(power["alpha_per_test"],
                                                                                       pp["two_sided"]))
                if sd_obs > 0 else None)
    paired = {"n_bars": int(diff.size), **up, "p_two_sided": p_two, "holm_adjusted_p": adj["broad_vs_narrow"],
              "sd_per_bar": sd_obs, "achieved_power_at_planned_effect": achieved, "stress_2x_costs": stress}
    rec_paired = {k: v for k, v in ev.get("paired", {}).items() if k != "definition"}
    check("paired_results", mismatches(rec_paired, paired))
    holm_rec = ev.get("holm", {})
    check("holm", mismatches({k: holm_rec.get(k) for k in ("adjusted", "alpha", "family_size")},
                             {"adjusted": adj, "alpha": test["holm_alpha"], "family_size": len(test["family"])}))
    detected = adj["broad_vs_narrow"] <= test["holm_alpha"] and (up["ci_low"] > 0 or up["ci_high"] < 0)
    label = ("NO_SYNTHETIC_DIFFERENCE" if not detected else
             "SYNTHETIC_DIFFERENCE_BROAD_AHEAD" if up["mean"] > 0 else "SYNTHETIC_DIFFERENCE_NARROW_AHEAD")
    lab_bad = [] if ev.get("label") == label else [f"label {ev.get('label')!r}, recomputed {label!r}"]
    bench = sr0(srs.size, var) if srs.size > 1 and var > 0 else float("nan")
    arm_labels = {}
    for arm in ARMS:
        det = ev.get("arms_detail", {}).get(arm, {})
        mo = rec[arm]["moments"]
        z, d = dsr(mo, bench)
        key = f"{arm}_vs_baseline"
        codes = sorted(c for c, failed in (
            ("holm", adj[key] > test["holm_alpha"]), ("bootstrap", vs[arm]["ci_low"] <= 0),
            ("dsr", d < test["dsr_bar"]), ("mean", rec[arm]["metrics"]["mean_net"] <= 0)) if failed)
        lab = "NO_SYNTHETIC_EDGE_VS_BASELINE" if codes else "SYNTHETIC_ARM_BEATS_BASELINE"
        arm_labels[arm] = lab
        pre = (("Holm-adjusted", "holm"), ("bootstrap lower", "bootstrap"), ("primary DSR", "dsr"),
               ("mean net", "mean"))
        rec_codes = sorted(c for r_ in det.get("reasons", []) for pr, c in pre if str(r_).startswith(pr))
        lab_bad += [f"{arm}: {x}" for x in mismatches(
            {"label": det.get("label"), "reason_codes": rec_codes, "trial_id": det.get("trial_id"),
             "outcome_sha256": det.get("outcome_sha256"), "vs_baseline": det.get("vs_baseline"),
             "holm_adjusted_p": det.get("holm_adjusted_p"), "dsr": det.get("dsr")},
            {"label": lab, "reason_codes": codes, "trial_id": ids[arm],
             "outcome_sha256": outcomes[arm]["outcome_sha256"], "vs_baseline": vs[arm], "holm_adjusted_p": adj[key],
             "dsr": {"dsr": d, "z": z, "sr0": bench, "sharpe": mo["sharpe"], "n_trials": int(srs.size)}})]
        if mismatches(det.get("metrics"), outcomes[arm]["metrics"]):
            lab_bad.append(f"{arm}: evaluation metrics differ from the sealed outcome")
    check("labels_and_dsr", lab_bad)
    static_bad = []
    for key, want in (("plan_id", plan_id), ("plan_content_sha256", entry["content_hash"]), ("trial_ids", ids),
                      ("world", plan["world"]), ("power", plan["power"])):
        if ev.get(key) != want:
            static_bad.append(f"evaluation {key} does not match the plan")
    if {a: ev.get("arms", {}).get(a, {}).get("symbols") for a in ARMS} != {a: plan["arms"][a]["symbols"] for a in ARMS}:
        static_bad.append("evaluation arms do not match the plan")
    check("evaluation_matches_plan", static_bad)

    now_n = len(trials)
    detail = {"checks": {k: sorted(set(v)) for k, v in sorted(checks.items())},
              "recomputed": {"label": label, "arm_labels": arm_labels,
                             "paired": {k: paired[k] for k in ("mean", "ci_low", "ci_high", "p_two_sided",
                                                               "holm_adjusted_p", "sd_per_bar")},
                             "arms": {a: {k: rec[a]["metrics"][k] for k in (
                                 "total_net_return", "stress_total_net_return", "total_cost", "max_drawdown",
                                 "effective_positions_mean", "mean_positions", "forced_delisting_exits")}
                                 for a in ARMS},
                             "min_holdout_bars": power["min_holdout_bars"],
                             "holdout_bars": plan["window"]["holdout_bars"],
                             "eligible_pairs": len(ranked), "datasets_verified": len(p["symbols"])},
              "plan_content_sha256": entry["content_hash"], "register_chain_head": digests[-1],
              "external_anchor_checked": expect_plan_sha256 is not None,
              "population_at_evaluation": len(p_trials), "population_now": now_n}
    if now_n > len(p_trials):
        detail["population_note"] = (f"{now_n - len(p_trials)} arm(s) were registered after this evaluation; a new "
                                     "evaluation would deflate over all of them")
    failed = sorted(k for k, v in checks.items() if v)
    return ("RECOMPUTED" if not failed else "REJECTED_MISMATCH"), dict(detail, failed_checks=failed)


def code_provenance() -> Dict[str, Any]:
    files = sorted({os.path.relpath(f, APP_ROOT).replace("\\", "/") for f in
                    [os.path.abspath(__file__)] + glob.glob(os.path.join(APP_ROOT, "core", "research_engine", "*.py"))})
    hashes = {f: sha256_bytes(open(os.path.join(APP_ROOT, f), "rb").read().replace(b"\r\n", b"\n")) for f in files}
    try:
        g = PV.git_state()
    except Exception as e:  # git missing: provenance cannot be verified
        g = {"commit": None, "branch": None, "dirty_files": [], "error": e.__class__.__name__}
    prefix = os.path.basename(APP_ROOT) + "/core/"
    dirty = [d.strip().strip('"') for d in g.get("dirty_files", [])]
    dirty_core = sorted(d for d in dirty if d.startswith(prefix))
    return {"git_head": g.get("commit"), "branch": g.get("branch"), "files": hashes,
            "uncommitted_core_paths": dirty_core, "all_core_committed": bool(g.get("commit")) and not dirty_core,
            "verifier_sha256": hashes.get("core/comparison_verifier.py")}


def verify_plan(root: str, plan_id: str, expect_plan_sha256: Optional[str] = None) -> Dict[str, Any]:
    root = os.path.abspath(root)
    if not isinstance(plan_id, str) or not PLAN_RE.match(plan_id):
        raise ValueError("plan ids look like 'cmp.<lower-case letters, digits, . _ ->'")
    prov = code_provenance()
    try:
        state, detail = _verify(root, plan_id, expect_plan_sha256)
    except (ValidationFailure, OSError, ValueError, KeyError, TypeError, IndexError) as e:
        state, detail = "REJECTED", {"reason": f"{e.__class__.__name__}: {e}"}
    status = ("VERIFIED_COMMITTED" if prov["all_core_committed"] else "VERIFIED_WORKING_TREE") \
        if state == "RECOMPUTED" else state
    rec = {"schema": 1, "kind": "synthetic_comparison_verification", "plan_id": plan_id, "status": status,
           "detail": detail, "research_only": True, "synthetic": True, "evidence": EVIDENCE,
           "eligible_for_profitability_claims": False, "eligible_for_promotion": False, "confirmatory_eligible": False,
           "promotion": promotion_decision(), "real_data_gates_pending": REAL_DATA_GATES, "code_provenance": prov}
    key = sha_obj({"plan_id": plan_id, "status": status, "detail": detail, "files": prov["files"]})[:16]
    d = os.path.join(root, VERIFY_DIR, plan_id)
    path = os.path.join(d, f"verification_{key}.json")
    try:
        write_once_bytes(path, (json.dumps(json.loads(canonical(rec)), indent=1, sort_keys=True) + "\n").encode())
        write_once_bytes(os.path.join(d, f"verification_{key}.md"), _markdown(rec).encode("utf-8"))
        rec["written"] = True
    except OutputExists:
        rec["written"] = False  # an identical verification is already recorded
    rec["path"] = path
    return rec


def _markdown(rec: Dict[str, Any]) -> str:
    p, d = rec["code_provenance"], rec["detail"]
    lines = [f"# Comparison verification: {rec['plan_id']}", "", f"**{rec['evidence']}**", "",
             f"Status: **{rec['status']}**.", f"Promotion: refused ({rec['promotion']['reason']})", "",
             f"Code: HEAD `{p['git_head']}` on `{p['branch']}`; all core files committed: "
             f"{p['all_core_committed']}.", ""]
    if "checks" in d:
        lines += ["| Check | Result |", "|---|---|"]
        lines += [f"| {k} | {'pass' if not v else 'FAIL: ' + '; '.join(v)[:300]} |" for k, v in d["checks"].items()]
    else:
        lines.append(f"Reason: {d.get('reason')}")
    return "\n".join(lines) + "\n"


def _inside_app_state(root: str) -> bool:
    real = os.path.normcase(os.path.join(APP_ROOT, "state"))
    r = os.path.normcase(os.path.abspath(root))
    return r == real or r.startswith(real + os.sep)


def main(argv=None) -> int:
    shadow_task().strip_credentials(os.environ)
    ap = argparse.ArgumentParser(prog="comparison_verifier", description="Independent verifier, synthetic comparison")
    ap.add_argument("--state-dir", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--plan", required=True)
    v.add_argument("--expect-plan-sha256", default=None)
    a = ap.parse_args(argv)
    if not a.state_dir or _inside_app_state(a.state_dir):
        print(json.dumps({"status": "REFUSED", "reason": "verify needs an explicit --state-dir outside the app's "
                                                         "state/"}))
        return O.EXIT_REFUSED
    try:
        rec = verify_plan(a.state_dir, a.plan, a.expect_plan_sha256)
    except ValueError as e:
        print(json.dumps({"status": "REFUSED", "reason": str(e)}))
        return O.EXIT_REFUSED
    print(json.dumps({k: rec[k] for k in ("plan_id", "status", "detail", "promotion", "path", "written")},
                     indent=1, sort_keys=True))
    return EXIT_VERIFIED if rec["status"].startswith("VERIFIED") else EXIT_NOT_VERIFIED


if __name__ == "__main__":
    sys.exit(main())
