"""Point-in-time top-N universe of USDT pairs, built offline from the daily files on disk (research-only).

    python research/build_universe.py --out state/research_auto_top50/UNIVERSE.json [--top 50] [--data-dir DIR]

**Why point-in-time.** Ranking today's biggest coins and testing them from 2019 would pick coins because they
survived and grew. Here the ranking is redone at the start of every calendar quarter from what was known then:
- a pair is eligible at quarter start Q if it has at least ``MIN_BARS`` daily bars in the ``WINDOW_DAYS`` days
  before Q and a bar on the day before Q (it was still trading);
- eligible pairs are ranked by their MEDIAN daily quote volume (USDT) over that window, ties by symbol;
- the top N are members from Q until the next quarter start. A coin that is later delisted simply stops ranking.
The first ranking is 2019-04-01 (the files start on 2019-01-01), so there are no members in the first quarter.

**Excluded by category** (declared below): stablecoins and fiat, wrapped / staked / commodity-backed tokens,
leveraged tokens. Pairs with fewer than 250 exploration bars are left out (the research loader needs them).

**Two halves.** Every member is assigned to the selection half or the check half by the parity of a hash of its
symbol: fixed, independent of prices, and roughly half of each quarter's members fall on each side. Coins are
listed alphabetically; the frozen portfolio book fills free slots in that order when more coins signal than fit.

Only bars up to 2024-12-31 are read: reading stops at the first later line (the same rule as the research loader).
No network code. The output is written once; an existing different file is refused, never replaced.
"""
import argparse
import hashlib
import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCHEMA = "of2.point_in_time_universe.v1"
EXPLORATION_END = "2024-12-31"
CSV_HEADER = "timestamp,created_at,Open,High,Low,Close,Volume,QuoteVolume,Trades"
WINDOW_DAYS, MIN_BARS, MIN_TOTAL_BARS = 90, 60, 250
FIRST_QUARTER, END = "2019-04-01", "2025-01-01"
STABLE_OR_FIAT = {"USDC", "BUSD", "TUSD", "PAX", "USDP", "DAI", "FDUSD", "UST", "USTC", "SUSD", "USDS", "USDSB",
                  "EUR", "GBP", "AUD", "BRL", "TRY", "RUB", "BIDR", "IDRT", "NGN", "UAH", "BKRW", "AEUR", "EURI",
                  "USD1", "XUSD", "BFUSD", "USDE", "PYUSD", "VAI", "ZAR", "PLN", "RON", "ARS", "MXN", "COP", "JPY",
                  "CZK", "USDD", "FRAX", "LUSD", "GUSD", "USDJ", "EURS"}
WRAPPED_OR_BACKED = {"WBTC", "WBETH", "BETH", "PAXG", "WETH", "BNSOL", "STETH", "WSTETH", "XAUT", "BTCB"}
LEVERAGED = re.compile(r"(UP|DOWN|BULL|BEAR)$")
NOT_LEVERAGED = {"JUP", "SUPER", "SYRUP"}


class UniverseError(RuntimeError):
    pass


def category(symbol):
    base = symbol[:-4] if symbol.endswith("USDT") else symbol
    if base in STABLE_OR_FIAT:
        return "stablecoin or fiat"
    if base in WRAPPED_OR_BACKED:
        return "wrapped, staked or commodity-backed"
    if LEVERAGED.search(base) and base not in NOT_LEVERAGED:
        return "leveraged token"
    return None


def read_quote_volume(path):
    """(daily quote volume indexed by UTC day, sha256 of the kept lines). Stops at the first bar after 2024."""
    h, days, vals = hashlib.sha256(), [], []
    with open(path, encoding="utf-8", newline="") as f:
        if f.readline().rstrip("\r\n") != CSV_HEADER:
            raise UniverseError(f"{os.path.basename(path)}: unexpected header")
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            if line[:10] > EXPLORATION_END:
                break
            p = line.split(",")
            if len(p) != 9:
                raise UniverseError(f"{os.path.basename(path)}: malformed bar at {line[:10]}")
            h.update((line + "\n").encode("utf-8"))
            days.append(line[:10])
            vals.append(float(p[7]))
    return pd.Series(vals, index=pd.to_datetime(days, utc=True), dtype=float), h.hexdigest()


def quarter_starts():
    return [str(d.date()) for d in pd.date_range(FIRST_QUARTER, END, freq="QS", tz="UTC") if str(d.date()) < END]


def build(data_dir, top=50):
    if isinstance(top, bool) or not isinstance(top, int) or not 2 <= top <= 200:
        raise UniverseError("top must be an integer from 2 to 200")
    symbols = sorted(f[:-7] for f in os.listdir(data_dir) if f.endswith("_1d.csv"))
    excluded, volume, inputs = {}, {}, {}
    for s in symbols:
        why = category(s) if s.endswith("USDT") else "not a USDT pair"
        if why:
            excluded[s] = why
            continue
        qv, sha = read_quote_volume(os.path.join(data_dir, f"{s}_1d.csv"))
        if len(qv) < MIN_TOTAL_BARS:
            excluded[s] = f"fewer than {MIN_TOTAL_BARS} exploration bars"
            continue
        volume[s], inputs[s] = qv, sha
    starts = quarter_starts()
    ranking, membership = {}, {}
    for i, q in enumerate(starts):
        t = pd.Timestamp(q, tz="UTC")
        nxt = starts[i + 1] if i + 1 < len(starts) else END
        score = {}
        for s, qv in volume.items():
            w = qv[(qv.index >= t - pd.Timedelta(days=WINDOW_DAYS)) & (qv.index < t)]
            if len(w) >= MIN_BARS and w.index[-1] == t - pd.Timedelta(days=1):
                score[s] = float(w.median())
        members = [s for s, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:top]]
        ranking[q] = members
        for s in members:
            spans = membership.setdefault(s, [])
            if spans and spans[-1][1] == q:
                spans[-1][1] = nxt                          # still a member: extend the span
            else:
                spans.append([q, nxt])
    ever = sorted(membership)
    half = {s: int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % 2 for s in ever}
    return {"schema": SCHEMA,
            "rule": {"top": top, "ranked_by": "median daily quote volume (USDT)", "window_days": WINDOW_DAYS,
                     "min_bars_in_window": MIN_BARS, "must_trade_on_the_day_before": True,
                     "re_ranked": "at every calendar quarter start, from bars before it only",
                     "first_ranking": FIRST_QUARTER, "last_bar": EXPLORATION_END,
                     "excluded_categories": ["stablecoin or fiat", "wrapped, staked or commodity-backed",
                                             "leveraged token"],
                     "halves": "selection half = even sha256(symbol)[:8], check half = odd; slot order alphabetical"},
            "main": [s for s in ever if half[s] == 0], "holdout": [s for s in ever if half[s] == 1],
            "membership": membership, "ranking": ranking, "excluded": excluded,
            "inputs_sha256": {s: inputs[s] for s in ever}, "candidates_ranked": len(volume)}


def write_once(path, doc):
    data = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8")
    if os.path.exists(path):
        with open(path, "rb") as f:
            if f.read() == data:
                return "UNCHANGED"
        raise UniverseError(f"{path} exists with different content; it is never replaced (use a new folder)")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return "WRITTEN"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="build_universe")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "historical", "binance"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=50)
    a = ap.parse_args(argv)
    try:
        doc = build(a.data_dir, a.top)
        status = write_once(a.out, doc)
    except UniverseError as e:
        print(json.dumps({"status": "REFUSED", "reason": str(e)}, indent=1))
        return 15
    sizes = [len(v) for v in doc["ranking"].values()]
    print(json.dumps({"status": status, "out": os.path.abspath(a.out), "coins_ever_members": len(doc["membership"]),
                      "selection_half": len(doc["main"]), "check_half": len(doc["holdout"]),
                      "quarters": len(sizes), "members_per_quarter_min_max": [min(sizes), max(sizes)],
                      "candidates_ranked": doc["candidates_ranked"], "excluded": len(doc["excluded"])}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
