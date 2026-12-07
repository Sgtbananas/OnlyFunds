"""Headless paper trading loop (simulated orders on NonKYC public market data).

CoinEx is retired from active venue options (core.venues) and no substitute venue is selected, so this
runner refuses to start (exit code 4) with the reason. It opens no ledger and creates no exchange client.

    python run_paper.py                      # config pairs, forever
    python run_paper.py --pairs BTCUSDT ETHUSDT --interval 15m --steps 10
    python run_paper.py --metrics-port 8000  # expose Prometheus metrics
    python run_paper.py --experimental       # unvalidated strategies, separate ledger

Default (validated) mode takes entries only from strategies approved by
validation (core.selection). Today none is, so it only manages open positions.
--experimental trades unapproved strategies into state/paper_experimental;
those results are labelled and are not evidence of an edge.

Shares its ledger with the Streamlit app (state/paper or state/paper_experimental);
a lock file stops both writing at the same time. Stop with Ctrl+C.
"""
from __future__ import annotations

import argparse
from functools import partial
import logging
import os
import sys
import time

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_ROOT)

from core import model_integrity, venues  # noqa: E402
from core.core_data import fetch_klines, get_client, venue_min_notional  # noqa: E402
from core.paper_trader import LedgerBusy, LedgerCorrupt, LedgerModeMismatch, PaperTrader  # noqa: E402
from core.ml_filter import load_bundle  # noqa: E402
from core.strategy_approval import (APPROVED, EXPERIMENTAL, paper_state_dir, resolve_ml_bundle,  # noqa: E402
                                    strategy_status)
from core.trade_execution import LIVE_TRADING_LOCKED, PaperExecutor  # noqa: E402
from utils.config import load_config, build_settings  # noqa: E402

STATE_DIR = os.environ.get("OF2_STATE_DIR") or os.path.join(APP_ROOT, "state")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="OnlyFunds 2 paper trader")
    p.add_argument("--pairs", nargs="+")
    p.add_argument("--interval")
    p.add_argument("--profile", choices=["Conservative", "Normal", "Aggressive"])
    p.add_argument("--strategy", choices=["auto", "trend_following", "mean_reversion", "stacked"])
    p.add_argument("--steps", type=int, default=0, help="0 = run forever")
    p.add_argument("--every", type=int, help="seconds between steps (default: config paper_refresh_seconds)")
    p.add_argument("--metrics-port", type=int, default=0)
    p.add_argument("--experimental", action="store_true",
                   help="trade unvalidated strategies in the separate experimental ledger (not evidence)")
    return p.parse_args(argv)


def start_metrics(port: int):
    try:
        from prometheus_client import Gauge, start_http_server
    except ImportError:
        logging.warning("prometheus_client not installed; metrics disabled")
        return None
    start_http_server(port)
    return {k: Gauge(f"onlyfunds_paper_{k}", f"OnlyFunds paper {k}") for k in
            ("equity", "cash", "open_positions", "trades", "unrealised_pnl", "heartbeat")}


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    assert LIVE_TRADING_LOCKED, "run_paper.py only supports paper trading"
    venue = venues.PAPER_DATA_VENUE
    try:
        venues.require_active(venue, "paper trading (run_paper.py)")
    except venues.VenueUnavailable as exc:
        logging.critical("%s Paper trading was not started; no ledger was opened.", venues.refusal_line(exc))
        return venues.EXIT_VENUE_UNAVAILABLE
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(APP_ROOT, ".env"))
    except ImportError:
        pass
    cfg = load_config()
    overrides = {k: v for k, v in (("interval", args.interval), ("strategy", args.strategy)) if v}
    overrides["kill_switch_file"] = os.path.join(STATE_DIR, "KILL_SWITCH")
    _, settings = build_settings(cfg, args.profile, overrides)
    settings.mode = EXPERIMENTAL if args.experimental else APPROVED
    status = strategy_status(settings.strategy)
    logging.info("Strategy '%s' validation status: %s. %s", settings.strategy, status.label, status.summary)
    if settings.mode == EXPERIMENTAL:
        logging.warning("EXPERIMENTAL paper account: entries from unvalidated strategies; results are kept in %s "
                        "and are not evidence of an edge", paper_state_dir(venues.paper_root(STATE_DIR), EXPERIMENTAL))
    else:
        logging.info("Validated-only paper account: entries need an approval from validation; open positions "
                     "are always managed")
    pairs = args.pairs or cfg.trading_pairs
    every = args.every or int(cfg.trading.get("paper_refresh_seconds", 60))
    client = get_client(venue)
    try:
        markets = client.get_markets()
    except Exception as exc:
        logging.warning("market metadata unavailable (%s); precision checks use defaults", exc)
        markets = None
    settings.risk.min_notional = venue_min_notional(settings.risk.min_notional, pairs, client=client, venue=venue)
    executor = PaperExecutor(settings.fee_rate, settings.slippage_pct, markets=markets,
                             min_notional=settings.risk.min_notional)
    want_ml = bool(settings.use_ml)
    model_path = os.path.join(STATE_DIR, "ml_filter.pkl")
    ml = resolve_ml_bundle(settings.mode, want_ml,
                           lambda: load_bundle(model_path) if model_integrity.verified(model_path) else None)
    if want_ml:   # same rule as the Streamlit app
        (logging.info if ml.status == "validated" else logging.warning)("ML filter: %s", ml.reason)
    settings.use_ml, bundle = ml.use_ml, ml.bundle
    ledger_dir = paper_state_dir(venues.paper_root(STATE_DIR, venue), settings.mode)
    try:                                  # this process keeps one venue until it is restarted
        venues.claim_ledger(ledger_dir, venue)
    except venues.VenueUnavailable as exc:
        logging.critical("%s Paper trading was not started.", venues.refusal_line(exc))
        return venues.EXIT_VENUE_UNAVAILABLE
    logging.info("Market data venue: %s", venues.venue_label(venue))
    try:
        trader = PaperTrader(settings, ledger_dir,
                             data_fn=partial(fetch_klines, client=client, venue=venue),
                             price_fn=lambda p: float(client.get_ticker(p)["last"]), executor=executor,
                             ml_bundle=bundle, quote_fn=getattr(client, "get_quote", None))
    except (LedgerCorrupt, LedgerModeMismatch) as exc:
        logging.critical("%s. Stopping.", exc)
        return 1
    gauges = start_metrics(args.metrics_port) if args.metrics_port else None
    logging.info("Paper trading %s on %s every %ss (profile %s, strategy %s, %s account)", pairs, settings.interval,
                 every, args.profile or cfg.profile, settings.strategy, settings.mode)
    n = 0
    try:
        while True:
            try:
                for d in trader.step(pairs):
                    if d["action"] in ("UNPRICED", "HALT", "ERROR", "SELL_FAILED"):
                        logging.error("%s %s: %s", d["pair"], d["action"], d["reason"])
                    elif d["action"] not in ("WAIT", "HOLD"):
                        logging.info("%s %s: %s", d["pair"], d["action"], d["reason"])
                issues = trader.reconcile()
                if issues:
                    logging.error("ledger reconciliation problems: %s", issues)
                m = trader.metrics()
                logging.info("equity %.2f (%.2f%%)%s, open %d, trades %d", m["equity"], m["total_return_pct"],
                             "" if m["equity_reliable"] else " STALE PRICES", m["open_positions"], m["trades"])
                if gauges:
                    for k in ("equity", "cash", "open_positions", "trades", "unrealised_pnl"):
                        gauges[k].set(m[k])
                    gauges["heartbeat"].set(time.time())
            except LedgerBusy as exc:
                logging.warning("%s; skipping this step", exc)
            except LedgerCorrupt as exc:
                logging.critical("%s. Stopping: fix or quarantine the ledger before restarting.", exc)
                return 1
            except Exception:
                logging.exception("paper step failed; will retry next interval")
            n += 1
            if args.steps and n >= args.steps:
                break
            time.sleep(every)
    except KeyboardInterrupt:
        logging.info("stopped by user")
    return 0


if __name__ == "__main__":
    sys.exit(main())
