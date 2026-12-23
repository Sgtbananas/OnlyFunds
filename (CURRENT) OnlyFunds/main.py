"""OnlyFunds 2 — Streamlit app.  Run:  streamlit run main.py

PAPER TRADING ONLY. Live order placement is locked in code
(core.trade_execution.LIVE_TRADING_LOCKED).
"""
from __future__ import annotations

import copy
from functools import partial
import json
import logging
import os
import sys
import time
from logging.handlers import RotatingFileHandler

import pandas as pd
import plotly.express as px
import streamlit as st

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(APP_ROOT, ".env"))
except ImportError:
    pass

from core import autotune, dashboard, evaluation, model_integrity, project_status, venues, whats_new
from core.backtester import run_backtest, run_out_of_sample
from core.coinex_client import INTERVAL_MAP, top_usdt_markets
from core.core_data import fetch_klines, get_client, normalize_ohlcv, venue_min_notional
from core.core_signals import STRATEGY_NAMES, generate_signals
from core.ml_filter import load_bundle, train_filter
from core.nonkyc_client import pegged_markets
from core.paper_trader import LedgerBusy, LedgerCorrupt, LedgerModeMismatch, PaperTrader, quarantine_ledger
from core.risk_manager import RiskManager
from core.safety_halt import (EVENTS_FILE, HOLD_RELEASE_PHRASE, RESUME_PHRASE, clear_kill_switch, entry_status,
                              read_halt, release_entry_hold)
from core.safety_limits import MAX_OPEN_POSITIONS_CEILING, global_entry_hold
from core.selection import load_approvals
from core.strategy_approval import (APPROVED, EXPERIMENTAL, ml_bundle_problem, ml_bundle_status, ml_evidence_summary,
                                    paper_state_dir, resolve_ml_bundle, strategy_status)
from core.trade_execution import LIVE_TRADING_LOCKED, PaperExecutor
from utils.config import PROFILES, Config, build_settings
from utils.helpers import BLACKLISTED_TOKENS
from utils import user_settings

STATE_DIR = os.environ.get("OF2_STATE_DIR") or os.path.join(APP_ROOT, "state")
LOG_DIR = os.environ.get("OF2_LOG_DIR") or os.path.join(APP_ROOT, "logs")   # tests point this at a temp folder
BACKTEST_RESULTS_FILE = os.path.join(STATE_DIR, "backtest_results.json")
ML_MODEL_PATH = os.path.join(STATE_DIR, "ml_filter.pkl")


def load_model(path: str):
    """A saved model is loaded only through ``load_bundle``'s single fingerprint-checked snapshot. A refusal raises
    ``model_integrity.ModelRefused`` (an error, never "no model"); None means no model file or an incompatible one.
    Other errors (for example running out of memory reading the file) also propagate; callers show them as failures."""
    return load_bundle(path)


def research_refusal() -> str:
    """Training and tuning must not move onto the thin, read-only paper-data venue."""
    if venues.PAPER_DATA_VENUE == "binance":
        return ("Training, strategy comparison and optimisation are off here: this is the rolling paper feed. Research "
                "uses the verified Binance historical datasets.")
    if venues.PAPER_DATA_VENUE in venues.active_venues():
        return ("Training, strategy comparison and optimisation are off here: NonKYC is read-only paper data and is "
                "too thin to train on. Research uses the verified Binance datasets.")
    return ""
KILL_SWITCH_FILE = os.path.join(STATE_DIR, "KILL_SWITCH")
USER_SETTINGS_PATH = user_settings.settings_path(STATE_DIR)    # allow-listed preferences; config.yaml is never written
SAFETY_EVENTS_PATH = os.path.join(STATE_DIR, EVENTS_FILE)
INTERVALS = [i for i in ("5m", "15m", "30m", "1h", "4h", "1d") if i in INTERVAL_MAP]

st.set_page_config(page_title="OnlyFunds 2", page_icon="📈", layout="wide")


# ------------------------------------------------------------------ setup
@st.cache_resource
def _setup_logging() -> logging.Logger:
    os.makedirs(LOG_DIR, exist_ok=True)
    root = logging.getLogger()
    if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        h = RotatingFileHandler(os.path.join(LOG_DIR, "onlyfunds.log"), maxBytes=5_000_000, backupCount=3,
                                encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(h)
        root.setLevel(logging.INFO)
    return logging.getLogger("onlyfunds.ui")


log = _setup_logging()


def load_cfg() -> Config:
    return Config(os.path.join(APP_ROOT, "config", "config.yaml"))


def venue_paper_dir(mode: str) -> str:
    """Each venue keeps its own paper ledgers, because the same coin trades at different prices on each."""
    return paper_state_dir(venues.paper_root(STATE_DIR), mode)


def cached_universe(limit: int) -> tuple:
    return _cached_universe(limit, venues.PAPER_DATA_VENUE)


def cached_klines(pair: str, interval: str, limit: int) -> tuple:
    return _cached_klines(pair, interval, limit, venues.PAPER_DATA_VENUE)


def cached_markets() -> tuple:
    return _cached_markets(venues.PAPER_DATA_VENUE)


@st.cache_data(ttl=600, show_spinner=False)
def _cached_universe(limit: int, venue_key: str) -> tuple:
    """(pairs, error). Ranked by 24h quote volume from the active exchange."""
    try:
        client = get_client(venue_key)
        return top_usdt_markets(client, limit=limit, exclude=BLACKLISTED_TOKENS | pegged_markets(client)), ""
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"


@st.cache_data(ttl=60, show_spinner=False)
def _cached_klines(pair: str, interval: str, limit: int, venue_key: str) -> tuple:
    try:
        df = fetch_klines(pair, interval, limit, venue=venue_key)
        return df, df.attrs.get("source", "exchange"), ""
    except Exception as exc:
        return pd.DataFrame(), "none", f"{type(exc).__name__}: {exc}"


@st.cache_data(ttl=600, show_spinner=False)
def _cached_markets(venue_key: str) -> tuple:
    try:
        return get_client(venue_key).get_markets(), ""
    except Exception as exc:
        return {}, f"{type(exc).__name__}: {exc}"


@st.cache_data(ttl=300, show_spinner=False)
def cached_strategy_status(name: str) -> tuple:
    """(approved, label, summary). Approval comes only from core.selection (validated v2 runs)."""
    try:
        status = strategy_status(name)
        return status.approved, status.label, status.summary
    except Exception as exc:
        return False, "NOT APPROVED", f"validation status unavailable ({type(exc).__name__}: {exc})"


@st.cache_data(ttl=300, show_spinner=False)
def cached_approval_count() -> int:
    try:
        return len(load_approvals())
    except Exception:
        return 0


def live_price(pair: str) -> float:
    return float(get_client().get_ticker(pair)["last"])


def show_error(context: str, exc: Exception) -> None:
    log.exception(context)
    st.error(f"{context}: {type(exc).__name__}: {exc}")


# Why missing closed candles stay missing, by core.core_data recovery status; any other status gives no reason.
HISTORY_GAP_REASONS = {
    "partial": "the exchange has not supplied them",
    "failed": "the exchange request failed and will be retried later",
    "paused": "requests are paused after an exchange problem and will resume later",
    "unsupported": "this exchange cannot supply older candles",
    "outside_horizon": "they are too old to request from the exchange",
    "skipped": "a consistency check failed, so they were not requested",
}


def _whole(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def _history_problem(history, loaded: int) -> str:
    """Why df.attrs["history"] cannot be trusted for the loaded candles; "" when it can."""
    if not isinstance(history, dict):
        return f"history is {type(history).__name__}, not a mapping"
    complete, missing, gaps, rows = (history.get(k) for k in ("complete", "missing_bars", "gaps", "rows"))
    if not isinstance(complete, bool) or not _whole(missing) or not isinstance(gaps, list):
        return f"complete={complete!r:.40} missing_bars={missing!r:.40} gaps={type(gaps).__name__}"
    if complete != (missing == 0) or complete != (not gaps):
        return f"complete={complete} disagrees with missing_bars={missing} and {len(gaps)} listed gap(s)"
    keys = ("exchange_latest", "exchange_recovered", "saved")
    if not isinstance(rows, dict) or not all(_whole(rows.get(k)) for k in keys):
        return f"rows={rows!r:.120}"
    if sum(rows[k] for k in keys) != loaded:
        return f"rows count {sum(rows[k] for k in keys)} candles but {loaded} were loaded"
    return ""


def market_data_notes(df: pd.DataFrame, source: str, context: str) -> list:
    """What the Market tab says about the loaded candles, as (Streamlit call, text) pairs.

    Details come from df.attrs["history"] (core.core_data.fetch_klines). Without it, as for saved candles after a
    failed exchange read, only the saved-candle warning is shown, as before. Counts cover the loaded candles only."""
    notes, history = [], df.attrs.get("history")
    unknown = isinstance(history, dict) and "complete" in history and history["complete"] is None
    problem = "" if "history" not in df.attrs or unknown else _history_problem(history, len(df))
    verified = "history" in df.attrs and not unknown and not problem
    if source != "exchange":
        bars = f"{len(df)} bars, last {df['timestamp'].iloc[-1] if 'timestamp' in df else '?'}"
        notes.append(("warning", f"The exchange is behind the saved candles; the newest shown are saved copies "
                                 f"({bars})." if verified
                      else f"Exchange data unavailable — showing saved candles ({bars})."))
    if "history" not in df.attrs:
        return notes
    if not verified:
        why = problem or f"{history.get('reason') or 'no reason given'}"[:200]
        log.warning("main.market_data_notes: %s: missing candles not checked: %s", context, why)
        return notes + [("warning", "Could not check this chart for missing candles.")]
    filled, missing = history["rows"]["exchange_recovered"], history["missing_bars"]
    if filled:
        notes.append(("info", f"Filled {filled} missing closed candle{'s' if filled != 1 else ''} in this chart from "
                              f"the exchange."))
    if not missing:
        return notes + [("caption", f"No gaps among the {len(df)} loaded candles.")]
    recovery = history.get("recovery")
    status = recovery.get("status") if isinstance(recovery, dict) else None
    why = HISTORY_GAP_REASONS.get(status) if isinstance(status, str) else None
    if why is None:
        shown = repr(status)[:60] if isinstance(recovery, dict) else f"unreadable ({type(recovery).__name__})"
        log.warning("main.market_data_notes: %s: %s candle(s) missing; recovery status %s gives no reason", context,
                    missing, shown)
    verb = f"{'is' if missing == 1 else 'are'} {'still ' if filled else ''}missing"
    return notes + [("warning", f"This chart has gaps: {missing} closed candle{'s' if missing != 1 else ''} {verb}"
                                f"{'; ' + why if why else ''}.")]


def fmt_metrics(m: dict) -> pd.DataFrame:
    rows = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if not isinstance(v, dict)}
    return pd.DataFrame(rows.items(), columns=["metric", "value"]).astype({"value": str})


# ---------------------------------------------------------------- sidebar
cfg = load_cfg()
tcfg = cfg.trading

st.sidebar.title("OnlyFunds 2")
if LIVE_TRADING_LOCKED:
    st.sidebar.success("🧪 Paper trading only. Live trading is locked.")
venues.sync_saved(STATE_DIR)                 # a selection saved in the Control Centre applies on the next page run
if venues.PAPER_DATA_VENUE in venues.PAPER_VENUES:
    chosen_venue = st.sidebar.selectbox("Market data", venues.PAPER_VENUES,
                                        index=venues.PAPER_VENUES.index(venues.PAPER_DATA_VENUE),
                                        format_func=venues.venue_label,
                                        help="Binance and NonKYC trade at different prices, so each has its own candles, "
                                             "quotes and paper ledger.")
    if chosen_venue != venues.PAPER_DATA_VENUE:
        venues.select_venue(chosen_venue, STATE_DIR)
        st.rerun()
elif "OF2_PAPER_DATA_VENUE" not in os.environ:
    st.sidebar.error("The saved market selection is unreadable, so no market data is being used.")

profile = st.sidebar.selectbox("Trading profile", PROFILES, index=PROFILES.index(cfg.profile),
                               help="Sets threshold, risk per trade and exposure caps (config.yaml → profiles).")
strategy = st.sidebar.selectbox("Strategy", STRATEGY_NAMES,
                                index=STRATEGY_NAMES.index(tcfg.get("strategy", "auto"))
                                if tcfg.get("strategy", "auto") in STRATEGY_NAMES else 0,
                                help="auto = pick by market regime: trend-up → trend following, "
                                     "range → mean reversion, high vol → stacked, down-trend → stand aside.")
strategy_ok, strategy_label, strategy_summary = cached_strategy_status(strategy)
(st.sidebar.success if strategy_ok else st.sidebar.warning)(
    f"Validation status of '{strategy}': **{strategy_label}**. {strategy_summary}")
interval = st.sidebar.selectbox("Candle interval", INTERVALS,
                                index=INTERVALS.index(cfg.default_interval) if cfg.default_interval in INTERVALS else 1)

universe_size = int(tcfg.get("pair_universe_size", 200))
universe, universe_err = cached_universe(universe_size)
if universe_err:
    st.sidebar.warning(f"No exchange pair list — using config pairs. ({universe_err[:120]})")
if st.sidebar.button("🔄 Refresh pair list"):
    _cached_universe.clear()     # the cache lives on the venue-keyed function, not on the wrapper
    st.rerun()
cfg_pairs = list(tcfg.get("pairs", ["BTCUSDT"]))
saved_pairs = user_settings.load(USER_SETTINGS_PATH).get("pairs") or []
options = list(dict.fromkeys(cfg_pairs + saved_pairs + universe))
pairs = st.sidebar.multiselect(f"Trading pairs ({len(universe)} live USDT pairs by volume)", options,
                               default=[p for p in (saved_pairs or cfg_pairs) if p in options] or options[:1])

with st.sidebar.expander("Advanced overrides"):
    _, prof_defaults = build_settings(cfg, profile)
    threshold = st.slider("Entry threshold", 0.05, 0.9, float(prof_defaults.threshold), 0.01)
    stop_mult = st.number_input("Stop-loss (× ATR)", 0.3, 10.0, float(prof_defaults.exit_rules.stop_atr_mult), 0.1)
    tp_mult = st.number_input("Take-profit (× ATR)", 0.3, 20.0, float(prof_defaults.exit_rules.tp_atr_mult), 0.1)
    use_trailing = st.checkbox("Trailing stop", value=prof_defaults.exit_rules.use_trailing)
    trail_mult = st.number_input("Trailing stop (× ATR)", 0.3, 10.0, float(prof_defaults.exit_rules.trail_atr_mult), 0.1)
    max_positions = st.number_input(
        "Max open positions", 1, MAX_OPEN_POSITIONS_CEILING,
        min(int(prof_defaults.risk.max_open_positions), MAX_OPEN_POSITIONS_CEILING),
        help=f"Hard ceiling {MAX_OPEN_POSITIONS_CEILING} (the frozen, validated value). It can be lowered, never raised; "
             "the paper trader enforces the same ceiling whatever this field says.")

overrides = dict(interval=interval, strategy=strategy, threshold=threshold, stop_atr_mult=stop_mult,
                 tp_atr_mult=tp_mult, use_trailing=use_trailing, trail_atr_mult=trail_mult,
                 max_open_positions=int(max_positions), kill_switch_file=KILL_SWITCH_FILE)
try:
    bt_cfg, paper_settings = build_settings(cfg, profile, overrides)
except ValueError as exc:
    st.error(f"Invalid settings: {exc}")
    st.stop()

# The frozen config/config.yaml is never written by the app (the T50/RS3 shadow stops if it changes). Only the
# allow-listed preferences in utils.user_settings are saved; profile, strategy, interval and exits are session-only.
if st.sidebar.button("💾 Save my pair selection", disabled=not pairs):
    try:
        user_settings.save(USER_SETTINGS_PATH, {"pairs": list(pairs)})
        if user_settings.load(USER_SETTINGS_PATH).get("pairs") == list(pairs):   # report only what is on disk
            st.sidebar.success(f"Pair selection saved ({len(pairs)} pair(s)).")
        else:
            st.sidebar.error(user_settings.save_failure_note(USER_SETTINGS_PATH, RuntimeError(
                f"read-back did not match the {len(pairs)} pair(s) just saved")))
    except Exception as exc:   # shown in plain words; path and exception are logged by save_failure_note
        st.sidebar.error(user_settings.save_failure_note(USER_SETTINGS_PATH, exc))
st.sidebar.caption("Profile, strategy, interval and exit settings apply to this session only and are not saved.")

st.sidebar.caption(f"Risk/trade {paper_settings.risk.risk_per_trade:.2%} · max position "
                   f"{paper_settings.risk.max_position_pct:.0%} · max exposure {paper_settings.risk.max_exposure_pct:.0%}")

# ------------------------------------------------------------------- tabs
st.title("📈 OnlyFunds 2")


@st.cache_data(ttl=60, show_spinner=False)
def _whats_new_rows() -> list[tuple[str, str]]:
    # WhatsNewError is not cached by st.cache_data, so a failure is retried on the next rerun.
    return [(f"{c.when:%Y-%m-%d %H:%M}", c.subject)
            for c in whats_new.recent_commits(APP_ROOT, limit=10, timeout=5.0)]


def _md_escape(text: str) -> str:
    return "".join("\\" + ch if ch in "\\`*_{}[]<>()#+-.!|~$" else ch for ch in text)


with st.expander("What's new", expanded=True):
    try:
        st.markdown("\n".join(f"- `{when}` {_md_escape(subject)}" for when, subject in _whats_new_rows()))
    except whats_new.WhatsNewError as exc:
        log.warning("What's new panel unavailable: %s", exc)
        st.warning(f"What's new could not be shown: {exc}")

tab_market, tab_bt, tab_paper, tab_ml, tab_research, tab_status = st.tabs(
    ["Market", "Backtest", "Paper trading", "ML & optimisation", "Research", "Risk & status"])


# ================================================================= MARKET
with tab_market:
    if not pairs:
        st.info("Select at least one trading pair in the sidebar.")
    else:
        c1, c2 = st.columns([1, 1])
        mpair = c1.selectbox("Pair", pairs, key="market_pair")
        mlimit = c2.slider("Candles", 200, 1000, 500, 50, key="market_limit")
        if st.button("Refresh market data"):
            _cached_klines.clear()
        df, source, err = cached_klines(mpair, interval, mlimit)
        if err:
            st.error(f"No market data for {mpair}: {err}")
        else:
            for kind, text in market_data_notes(df, source, f"{mpair} {interval}"):
                getattr(st, kind)(text)
            try:
                sig = generate_signals(df, strategy=strategy, threshold=threshold,
                                       params=bt_cfg.signal_params, indicator_params=bt_cfg.indicator_params)
                last = sig.iloc[-1]
                k = st.columns(6)
                k[0].metric("Last close", f"{last['Close']:.6g}")
                k[1].metric("Signal", f"{last['signal']:+.2f}")
                k[2].metric("Confidence", f"{last['confidence']:.2f}")
                k[3].metric("Regime", str(last["regime"]))
                k[4].metric("Strategy", str(last["strategy"]))
                k[5].metric("Decision", "ENTRY" if last["entry"] else ("EXIT" if last["exit"] else "—"))
                st.plotly_chart(dashboard.price_chart(sig.tail(mlimit), mpair), use_container_width=True)
                st.plotly_chart(dashboard.signal_chart(sig.tail(mlimit), threshold), use_container_width=True)
                st.caption(f"Data source: {source}. Indicators use completed candles only.")
            except Exception as exc:
                show_error("Signal computation failed", exc)


# =============================================================== BACKTEST
with tab_bt:
    st.subheader("Strategy-aware backtest")
    st.caption("Signals at a bar's close execute at the next bar's open. Includes fees "
               f"({bt_cfg.fee_rate:.2%}) and slippage ({bt_cfg.slippage_pct:.2%}).")
    c1, c2, c3, c4 = st.columns(4)
    bt_pairs = c1.multiselect("Pairs", pairs, default=pairs[:1], key="bt_pairs")
    bt_limit = c2.slider("Candles (max 1000 per request; cache extends history)", 300, 1000, 1000, 50)
    bt_capital = c3.number_input("Starting capital (USDT)", 10.0, 1e7, float(bt_cfg.initial_capital), 10.0)
    oos = c4.checkbox("Out-of-sample split", value=True, help="Report the last 30% separately.")
    upload = st.file_uploader("…or backtest an uploaded OHLCV CSV (columns: timestamp, open, high, low, close)",
                              type=["csv"])
    if st.button("▶ Run backtest", type="primary"):
        bt_cfg.initial_capital = float(bt_capital)
        jobs = []
        if upload is not None:
            try:
                jobs.append((os.path.splitext(upload.name)[0], normalize_ohlcv(pd.read_csv(upload)), "upload"))
            except Exception as exc:
                show_error("Could not read CSV", exc)
        for p in bt_pairs:
            df, source, err = cached_klines(p, interval, bt_limit)
            if err:
                st.error(f"{p}: no data ({err})")
            else:
                jobs.append((p, df, source))
        summaries, saved = [], []
        for name, df, source in jobs:
            try:
                with st.spinner(f"Backtesting {name}…"):
                    if oos:
                        both = run_out_of_sample(df, bt_cfg, name)
                        res = both["out_of_sample"]
                        summaries.append({"pair": name, "segment": "in-sample", **both["in_sample"].metrics})
                        summaries.append({"pair": name, "segment": "out-of-sample", **res.metrics})
                    else:
                        res = run_backtest(df, bt_cfg, name)
                        summaries.append({"pair": name, "segment": "full", **res.metrics})
                st.markdown(f"#### {name} <small>({source}, {len(df)} bars)</small>", unsafe_allow_html=True)
                m = res.metrics
                k = st.columns(6)
                k[0].metric("Return", f"{m['total_return_pct']:.2f}%",
                            f"buy&hold {m['buy_and_hold_return_pct']:.2f}%", delta_color="off")
                k[1].metric("Trades", m["trades"])
                k[2].metric("Win rate", f"{m['win_rate_pct']:.1f}%")
                k[3].metric("Max drawdown", f"{m['max_drawdown_pct']:.2f}%")
                k[4].metric("Profit factor", f"{m['profit_factor']:.2f}")
                k[5].metric("Fees paid", f"{m['fees_paid']:.2f}")
                k2 = st.columns(6)
                k2[0].metric("Expectancy / trade", f"{m['expectancy']:.4f}")
                k2[1].metric("Trades / day", f"{m['trades_per_day']:.2f}")
                k2[2].metric("Sharpe", f"{m['sharpe']:.2f}")
                k2[3].metric("Sortino", f"{m['sortino']:.2f}")
                k2[4].metric("Return / max DD", f"{m['return_over_max_dd']:.2f}")
                k2[5].metric("Exposure", f"{m['exposure_pct']:.1f}%")
                if m["missing_candles"]:
                    st.warning(f"{m['missing_candles']} missing candle(s) in this data; indicators around gaps "
                               "are less reliable.")
                if m["by_regime"]:
                    st.caption("Results by market regime at entry:")
                    st.dataframe(pd.DataFrame(m["by_regime"]).T, use_container_width=True)
                try:
                    eq_fig = dashboard.equity_chart(res.equity, f"{name} equity")
                except ValueError as exc:  # the results below are still valid without the chart
                    show_error(f"Equity chart for {name} cannot be drawn", exc)
                else:
                    st.plotly_chart(eq_fig, use_container_width=True)
                if len(res.trades):
                    st.dataframe(res.trades.drop(columns=["id"]), use_container_width=True, height=260)
                if res.open_position:
                    st.info(f"Open at end: {res.open_position['qty']:.6g} @ {res.open_position['entry_price']:.6g}, "
                            f"unrealised PnL {m['unrealised_pnl']:.4f}")
                for s in autotune.suggest_tuning_parameters(m):
                    st.caption("• " + s)
                saved.append({"pair": name, "metrics": m, "trades": res.trades.to_dict("records")})
            except Exception as exc:
                show_error(f"Backtest failed for {name}", exc)
        if summaries:
            st.markdown("### Summary")
            st.dataframe(pd.DataFrame(summaries).drop(columns=["exit_reasons"], errors="ignore"),
                         use_container_width=True)
            os.makedirs(STATE_DIR, exist_ok=True)
            with open(BACKTEST_RESULTS_FILE, "w", encoding="utf-8") as f:
                json.dump({"time": time.time(), "config": bt_cfg.as_dict(), "results": saved}, f, default=str)
    elif os.path.exists(BACKTEST_RESULTS_FILE):
        try:
            with open(BACKTEST_RESULTS_FILE, encoding="utf-8") as f:
                prev = json.load(f)
            st.caption(f"Last saved backtest ({time.strftime('%Y-%m-%d %H:%M', time.localtime(prev['time']))}):")
            st.dataframe(pd.DataFrame([{"pair": r["pair"], **{k: v for k, v in r["metrics"].items()
                                                              if not isinstance(v, dict)}}
                                       for r in prev.get("results", [])]), use_container_width=True)
        except Exception as exc:
            st.caption(f"Previous results unreadable: {exc}")


# ================================================================== PAPER
PAPER_MODE_LABELS = {APPROVED: "Validated strategies only (default)",
                     EXPERIMENTAL: "Experimental: unvalidated strategies (separate account)"}


def make_trader(mode: str) -> PaperTrader:
    venue = venues.PAPER_DATA_VENUE
    client = get_client(venue)
    markets, _ = _cached_markets(venue)
    minimum = venue_min_notional(paper_settings.risk.min_notional, pairs, client=client, venue=venue)
    ex = PaperExecutor(paper_settings.fee_rate, paper_settings.slippage_pct, markets=markets or None,
                       min_notional=minimum)
    settings = copy.deepcopy(paper_settings)
    settings.risk.min_notional = minimum
    settings.mode = mode
    want_ml = bool(paper_settings.use_ml or st.session_state.get("use_ml"))
    ml = resolve_ml_bundle(mode, want_ml, lambda: load_bundle(ML_MODEL_PATH))   # checked snapshot; same rule as run_paper.py
    if want_ml and ml.status != "validated":
        log.warning("ML gate (%s account): %s", mode, ml.reason)
    settings.use_ml = ml.use_ml
    folder = paper_state_dir(venues.paper_root(STATE_DIR, venue), mode)
    venues.claim_ledger(folder, venue)
    return PaperTrader(settings, folder,
                       data_fn=partial(fetch_klines, client=client, venue=venue),
                       price_fn=lambda pair: float(client.get_ticker(pair)["last"]), executor=ex,
                       ml_bundle=ml.bundle, quote_fn=getattr(client, "get_quote", None))


def ledger_exists(mode: str) -> bool:
    return os.path.exists(os.path.join(venue_paper_dir(mode), "paper_ledger.json"))


def render_paper(trader: PaperTrader) -> None:
    issues = trader.reconcile()
    if issues:
        st.error("Ledger reconciliation failed; new entries are blocked: " + "; ".join(issues))
    m = trader.metrics()
    led = trader.ledger
    if m["unpriced_positions"]:
        st.error("🛑 No fresh price for open position(s): " + ", ".join(
            f"{p} ({led['unpriced'][p]['reason']}, since {led['unpriced'][p]['since'][:16]})"
            for p in m["unpriced_positions"]) + ". New entries are blocked; equity below is a stale estimate and "
            f"the drawdown check values these positions at their stop (equity {m['equity_conservative']:.2f}).")
    if led.get("pre_gate_history"):
        st.warning("This ledger contains trades made before the strategy approval gate existed; they were not "
                   "approval-gated.")
    k = st.columns(7)
    k[0].metric("Equity" if m["equity_reliable"] else "Equity (stale prices)", f"{m['equity']:.2f}",
                f"{m['total_return_pct']:+.2f}%")
    k[1].metric("Cash", f"{m['cash']:.2f}")
    k[2].metric("Open positions", m["open_positions"])
    k[3].metric("Realised PnL", f"{m['realised_pnl']:.4f}")
    k[4].metric("Unrealised PnL", f"{m['unrealised_pnl']:.4f}")
    k[5].metric("Win rate", f"{m['win_rate_pct']:.1f}%", f"{m['trades']} trades", delta_color="off")
    k[6].metric("Max drawdown", f"{m['max_drawdown_pct']:.2f}%")
    if m["kill_switch"]:
        st.error("Kill switch is ACTIVE — no new entries. Clear it in 'Risk & status' when ready.")
    if m["ml_filter"] == "unvalidated":
        st.warning("ML filter in use is NOT validated (not independently verified); experimental account only.")
    try:
        eq_frame = dashboard.paper_equity_frame(led.get("equity_history", []))
    except ValueError as exc:
        st.error(f"Paper equity chart cannot be drawn: {exc}")
    else:
        if eq_frame.empty:
            st.info("No equity history yet: the chart appears after the first completed paper step.")
        else:
            try:
                eq_fig = dashboard.equity_chart(eq_frame, "Paper equity")
            except ValueError as exc:
                show_error("Paper equity chart cannot be drawn", exc)
            else:
                st.plotly_chart(eq_fig, use_container_width=True)
                st.caption(f"{len(eq_frame)} equity point(s) from {eq_frame['time'].iloc[0]:%Y-%m-%d %H:%M} to "
                           f"{eq_frame['time'].iloc[-1]:%Y-%m-%d %H:%M} UTC; lower panel is drawdown from the "
                           "running peak.")
    st.markdown("**Open positions**")
    if led["positions"]:
        rows = []
        for pair, p in trader.positions.items():
            px = float(led["last_prices"].get(pair, p.entry_price))
            age = m["price_age_s"].get(pair)
            rows.append({"pair": pair, "selected": pair in pairs, "qty": p.qty, "entry": p.entry_price,
                         "price": px, "price_source": led.get("price_info", {}).get(pair, {}).get("source", "none"),
                         "price_age_s": None if age is None else round(age), "fresh": pair not in led["unpriced"],
                         "stop": p.effective_stop, "take_profit": p.take_profit,
                         "unrealised_pnl": p.unrealised_pnl(px, trader.executor.fee_rate),
                         "strategy": p.strategy, "opened": p.entry_time})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        if any(not r["selected"] for r in rows):
            st.caption("Positions on pairs that are not selected are still managed (stops, take-profit, signal "
                       "exits); no new entries are taken on those pairs.")
    else:
        st.caption("No open positions.")
    st.markdown("**Trade ledger**")
    if led["trades"]:
        st.dataframe(pd.DataFrame(led["trades"]).iloc[::-1].drop(columns=["id"], errors="ignore"),
                     use_container_width=True, height=260)
    else:
        st.caption("No closed trades yet.")
    with st.expander(f"Decision log ({len(led['decisions'])})"):
        st.dataframe(pd.DataFrame(led["decisions"][-300:]).iloc[::-1], use_container_width=True, height=300)
    if led["failed_orders"]:
        with st.expander(f"Failed simulated orders ({len(led['failed_orders'])})"):
            st.dataframe(pd.DataFrame(led["failed_orders"]), use_container_width=True)


with tab_paper:
    st.subheader("Paper trading (simulated orders; needs an active exchange for live data)")
    st.caption("Decides once per completed candle. Orders are simulated with fees and slippage; nothing is sent "
               "to the exchange. For unattended operation run `python run_paper.py` instead of keeping this tab open.")
    paper_mode = st.radio("Paper account", [APPROVED, EXPERIMENTAL], format_func=PAPER_MODE_LABELS.get,
                          key="paper_mode", horizontal=True)
    trader = None
    if paper_mode == APPROVED:
        n_approved = cached_approval_count()
        if n_approved == 0:
            st.info("Validated-only account: no strategy has passed validation, so **no new entries will be "
                    "taken**. Open positions are still managed. To test an unvalidated strategy, use the "
                    "experimental account.")
        else:
            st.caption(f"{n_approved} validated approval(s): entries only from approved strategies in the "
                       "regimes their evidence covers.")
        ready = True
    else:
        st.warning("🧪 **EXPERIMENTAL PAPER ACCOUNT.** Entries come from strategies that have not passed "
                   f"validation ('{strategy}': {strategy_label}). Results are kept in a separate ledger "
                   "(state/paper_experimental), every record is labelled 'experimental', and they are **not "
                   "evidence of an edge**.")
        ready = st.checkbox("I understand experimental results are not evidence and must not be combined with "
                            "validated results", key="paper_exp_ack")
    if ready:
        try:
            trader = make_trader(paper_mode)
        except LedgerCorrupt as exc:
            st.error(f"Paper ledger cannot be read: {exc}")
            st.caption(f"Nothing was overwritten. Inspect {venue_paper_dir(paper_mode)} first if you "
                       "need the history.")
            if st.checkbox("I understand the corrupt ledger will be moved aside, not deleted") and \
                    st.button("Move corrupt ledger aside and start a new paper account"):
                moved = quarantine_ledger(venue_paper_dir(paper_mode))
                st.success(f"Moved: {moved}. Reload the page.")
        except LedgerModeMismatch as exc:
            st.error(f"Paper ledger refused: {exc}")
        except Exception as exc:
            show_error("Could not open paper ledger", exc)
    held = list(trader.ledger["positions"]) if trader is not None else []
    if st.session_state.pop("force_auto_off", False):   # set after the kill switch is cleared: never auto-resume
        st.session_state["paper_auto"] = False
    c1, c2, c3 = st.columns([1, 1, 2])
    run_once = c1.button("▶ Run one step now", type="primary", disabled=trader is None or not (pairs or held))
    auto = c2.toggle("Auto-run", key="paper_auto", disabled=trader is None,
                     help="Runs a step every refresh interval while this tab is open.")
    refresh_s = int(tcfg.get("paper_refresh_seconds", 60))

    def do_step():
        try:
            decisions = trader.step(pairs)
            acted = [d for d in decisions if d["action"] in ("BUY", "SELL", "BUY_FAILED", "SELL_FAILED", "ERROR",
                                                             "DATA_ERROR", "HALT", "UNPRICED", "PRICED")]
            for d in acted:
                msg = f"{d['pair']}: {d['action']} — {d['reason']}"
                if "FAIL" in d["action"] or "ERROR" in d["action"] or d["action"] in ("HALT", "UNPRICED"):
                    st.error(msg)
                else:
                    st.info(msg)
            rejected = sum(d["action"] == "REJECTED" for d in decisions)
            if rejected:
                st.caption(f"{rejected} entry signal(s) rejected by the approval gate (see the decision log).")
        except LedgerBusy as exc:
            st.warning(str(exc))
        except Exception as exc:
            show_error("Paper step failed", exc)

    if trader is None:
        pass
    elif run_once:
        do_step()

    if trader is None:
        pass
    elif auto:
        @st.fragment(run_every=refresh_s)
        def auto_panel():
            do_step()
            st.caption(f"Auto-run: last step {time.strftime('%H:%M:%S')}, every {refresh_s}s.")
            render_paper(trader)
        auto_panel()
    else:
        render_paper(trader)


# ===================================================== ML & OPTIMISATION
with tab_ml:
    st.subheader("ML entry filter")
    st.caption("Predicts whether an entry hits take-profit before stop-loss. Trained on a chronological split with "
               "a purge gap. Its report flags it useful if, on a held-out slice, it passes the ML screening "
               "thresholds (AUC, accepted trades, and accepted trades earning more per trade after fees and slippage "
               "than taking every signal). That is a preliminary screening result computed by the training run "
               "itself: it is not independent validation and not evidence that any strategy is profitable.")
    try:                                     # a damaged file must never crash the tab
        bundle, ml_load_error = load_model(ML_MODEL_PATH), None
    except Exception as exc:
        bundle, ml_load_error = None, f"{type(exc).__name__}: {exc}"
    ml_state = "invalid" if ml_load_error else ml_bundle_status(bundle)   # same check the paper trader applies
    if ml_load_error:
        st.error(f"Saved ML model could not be read and will not be used: {ml_load_error}")
    elif ml_state == "invalid":
        st.error(f"Saved ML model is unusable and will not be used: {ml_bundle_problem(bundle)}")
    elif bundle:
        rep = bundle["report"]
        edge = ml_state == "validated"

        def _fig(key: str, spec: str) -> str:
            v = rep.get(key)
            try:                             # a huge int overflows float formatting: show n/a, never crash the tab
                ok = isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")
                return format(v, spec) if ok else "n/a"
            except (OverflowError, TypeError, ValueError):
                return "n/a"

        trained = rep.get("trained_at")
        (st.success if edge else st.warning)(
            f"Saved model: {'independently verified' if edge else 'NOT validated'} — "
            f"validation AUC {_fig('validation_auc', '.3f')}; expectancy after costs "
            f"{_fig('validation_expectancy_r_accepted', '+.3f')}R on accepted trades vs "
            f"{_fig('validation_expectancy_r_all', '+.3f')}R taking every signal "
            f"(trained {trained[:16] if isinstance(trained, str) and trained else 'n/a'}).")
        if not edge:
            st.warning(f"Evidence level: {ml_evidence_summary(bundle)}. It is treated as NOT validated.")
        with st.expander("Model report"):
            try:
                st.json(json.loads(json.dumps(rep, default=str)))
            except Exception as exc:
                st.warning(f"The model report cannot be displayed ({type(exc).__name__}).")
    else:
        st.info("No ML filter trained yet.")
    ml_allowed = ml_state == "validated" or (ml_state == "unvalidated" and paper_mode == EXPERIMENTAL)
    use_ml = st.checkbox("Gate paper-trading entries with the ML filter", key="use_ml",
                         disabled=not ml_allowed,
                         help="Available only when the saved model is independently verified, or in the "
                              "experimental paper account.")
    refused = research_refusal()
    if refused:
        st.warning(refused)
    c1, c2 = st.columns(2)
    ml_pairs = c1.multiselect("Training pairs", pairs, default=pairs[:3], key="ml_pairs")
    if c2.button("Train ML filter", disabled=not ml_pairs or bool(refused)):
        frames = {}
        for p in ml_pairs:
            df, source, err = cached_klines(p, interval, 1000)
            if err:
                st.error(f"{p}: {err}")
            else:
                frames[p] = df
        if frames:
            try:
                with st.spinner("Training…"):
                    b = train_filter(frames, bt_cfg.exit_rules, threshold=bt_cfg.ml_threshold, strategy=strategy,
                                     signal_threshold=threshold, save_path=ML_MODEL_PATH)
                model_integrity.record(ML_MODEL_PATH)
                st.json(b["report"])
            except Exception as exc:
                show_error("ML training failed", exc)
    if st.button("Compare rule-only vs ML-gated (out-of-sample)", disabled=not pairs or bool(refused)):
        df, source, err = cached_klines(pairs[0], interval, 1000)
        if err:
            st.error(err)
        else:
            try:
                with st.spinner("Training on first 70%, testing on last 30%…"):
                    r = autotune.ml_out_of_sample_backtest(df, bt_cfg, pairs[0])
                st.dataframe(pd.DataFrame({"rule_only": r["rule_only"], "ml_gated": r["ml_gated"]})
                             .drop(index=["exit_reasons"], errors="ignore").astype(str), use_container_width=True)
                st.caption(f"Model trained only on the first 70% of {pairs[0]}; useful={r['report']['useful']}.")
            except Exception as exc:
                show_error("ML comparison failed", exc)

    st.divider()
    st.subheader("Strategy comparison (does anything have an edge?)")
    st.caption("Every strategy on the selected pairs: fixed defaults plus walk-forward out-of-sample. "
               "'credible_edge' requires profit factor > 1.1, beating buy-and-hold, positive walk-forward "
               "results on most folds and at least 30 trades. Slow: a few backtests per pair and strategy.")
    cmp_pairs = st.multiselect("Pairs to compare", pairs, default=pairs[:1], key="cmp_pairs")
    if st.button("Compare strategies", disabled=not cmp_pairs or bool(refused)):
        frames = {}
        for p in cmp_pairs:
            df, source, err = cached_klines(p, interval, 1000)
            if err:
                st.error(f"{p}: {err}")
            else:
                frames[p] = df
        if frames:
            try:
                with st.spinner("Evaluating…"):
                    ev = evaluation.evaluate(frames, bt_cfg)
                st.dataframe(ev["verdict"], use_container_width=True)
                st.dataframe(ev["fixed"], use_container_width=True)
                st.dataframe(ev["walk_forward"], use_container_width=True)
            except Exception as exc:
                show_error("Strategy comparison failed", exc)

    st.divider()
    st.subheader("Parameter optimisation (train → out-of-sample)")
    st.caption("Grid search on the first 70% only, then one evaluation on the unseen 30%. Results are never "
               "applied automatically.")
    c1, c2 = st.columns(2)
    opt_pair = c1.selectbox("Pair", pairs or ["BTCUSDT"], key="opt_pair")
    wf = c2.checkbox("Walk-forward (4 folds)")
    if st.button("Run optimisation", disabled=bool(refused)):
        df, source, err = cached_klines(opt_pair, interval, 1000)
        if err:
            st.error(err)
        else:
            try:
                with st.spinner("Optimising…"):
                    if wf:
                        r = autotune.walk_forward(df, bt_cfg, pair=opt_pair)
                        st.metric("Compounded out-of-sample return", f"{r['oos_compounded_return_pct']:.2f}%",
                                  f"{r['profitable_folds']}/{r['n_folds']} folds profitable", delta_color="off")
                        st.dataframe(r["folds"].astype(str), use_container_width=True)
                    else:
                        r = autotune.optimise(df, bt_cfg, pair=opt_pair)
                        if r["best_params"] is None:
                            st.warning(r["reason"])
                        else:
                            (st.success if r["confirmed"] else st.warning)(
                                f"Best in-sample params {r['best_params']} — out-of-sample: {r['reason']}.")
                            st.dataframe(pd.DataFrame({"in_sample": r["in_sample"],
                                                       "out_of_sample": r["out_of_sample"]})
                                         .drop(index=["exit_reasons"], errors="ignore").astype(str),
                                         use_container_width=True)
                        st.dataframe(r["table"], use_container_width=True, height=250)
            except Exception as exc:
                show_error("Optimisation failed", exc)


# ========================================================== RISK & STATUS
with tab_status:
    st.subheader("Capital protection")
    c1, c2 = st.columns(2)
    c1.markdown("**Risk limits (active profile + overrides)**")
    c1.json({k: v for k, v in paper_settings.risk.as_dict().items() if k != "kill_switch_file"})
    c2.markdown("**Exit rules**")
    c2.json(paper_settings.exit_rules.__dict__)
    risk_ctl = RiskManager(paper_settings.risk)
    halt = read_halt(risk_ctl)
    ks = halt.active
    if ks:
        st.error(f"**Kill switch: 🛑 ACTIVE** ({halt.kind.lower()} halt; applies to both paper accounts). "
                 f"Reason recorded: {halt.reason}")
    else:
        st.markdown("**Kill switch:** off (applies to both paper accounts)")
    ks_message = st.session_state.pop("ks_message", None)
    if ks_message and not ks:   # shown only when the switch is verifiably off
        st.success(ks_message)
    accounts = {}
    for mode in (APPROVED, EXPERIMENTAL):
        if mode == APPROVED or ledger_exists(mode):
            try:
                accounts[mode] = make_trader(mode)
            except LedgerBusy as exc:
                st.warning(f"{mode} account: {exc}")
            except (LedgerCorrupt, LedgerModeMismatch) as exc:
                st.error(f"{mode} account: paper ledger cannot be read: {exc} (see the Paper trading tab)")
            except Exception as exc:
                show_error(f"Status panel error ({mode} account)", exc)
    n_approvals = cached_approval_count()
    for mode, tr in accounts.items():   # what the backend says now; the UI never claims trading has resumed
        try:
            blocks = entry_status(tr, n_approvals if mode == APPROVED else None)
        except Exception as exc:
            blocks = [f"status unavailable ({type(exc).__name__})"]
        if blocks:
            st.warning(f"**{PAPER_MODE_LABELS[mode]}: new entries BLOCKED** ({'; '.join(blocks)}).")
        else:
            st.info(f"**{PAPER_MODE_LABELS[mode]}: no account-level block on new entries.** Entries still need a "
                    "step to run, an entry signal and the per-trade checks.")
    try:
        b1, b2, b3 = st.columns(3)
        confirm_stop = b1.checkbox("Confirm emergency stop")
        if b1.button("🛑 Emergency stop (close all paper positions)", disabled=not confirm_stop):
            risk_ctl.engage_kill_switch("manual emergency stop from UI")
            closed = []
            for mode, tr in accounts.items():
                closed += tr.emergency_stop("manual emergency stop from UI")
            stale = [c["pair"] for c in closed if c.get("stale_price")]
            st.warning(f"Kill switch engaged; {len(closed)} paper position(s) closed across "
                       f"{len(accounts)} account(s)." + (f" Closed without a fresh price: {', '.join(stale)}."
                                                          if stale else ""))
        b2.caption("Clearing the kill switch is guarded: see below.")
        if b3.button("Reconcile paper ledger"):
            for mode, tr in accounts.items():
                issues = tr.reconcile()
                if issues:
                    st.error(f"{mode} account: " + "; ".join(issues))
                else:
                    st.success(f"Ledger consistent ({mode} account).")
        if ks:
            with st.expander("Clear the kill switch (guarded)"):
                st.markdown(
                    "Clearing is refused unless **all** of these hold for **every** account shown here: it has a "
                    "ledger and a recent, reliable completed step (run one step first if needed); a market price was "
                    "recorded recently; no open positions or pending exits; the ledger reconciles; and it is not at "
                    f"or beyond its {100 * risk_ctl.limits.max_drawdown_pct:.0f}% drawdown limit (the high-water mark "
                    "is never reset). Clearing does **not** restart trading: new entries stay **on hold** in every "
                    "account, including `run_paper.py`, until you resume them below, and Auto-run is switched off.")
                phrase = st.text_input(f"Type {RESUME_PHRASE} to confirm", key="ks_phrase")
                if st.button("Clear kill switch (after safety checks)", key="ks_clear"):
                    result = clear_kill_switch(phrase, accounts, risk_ctl, SAFETY_EVENTS_PATH)
                    if result.cleared and not risk_ctl.kill_switch_active():
                        st.session_state["force_auto_off"] = True
                        st.session_state["ks_message"] = result.message
                        st.rerun()
                    else:
                        st.error(result.message + " Reasons: " + "; ".join(result.problems))
        global_hold = global_entry_hold(KILL_SWITCH_FILE)   # covers every account, including ones created later
        held_accounts = [m for m, tr in accounts.items() if tr.ledger.get("entry_hold")]
        if (global_hold or held_accounts) and not ks:
            with st.expander("Resume new entries (guarded)"):
                st.markdown(
                    "New entries are **on hold for every paper account** (including accounts created after the kill "
                    "switch was cleared). Resuming re-runs every safety check (fresh data, reconciliation, no open "
                    "positions or pending exits, drawdown limit) on every account. Exits and position management "
                    "were never paused.")
                hold_phrase = st.text_input(f"Type {HOLD_RELEASE_PHRASE} to confirm", key="hold_phrase")
                if st.button("Resume new entries (after safety checks)", key="hold_release"):
                    result = release_entry_hold(hold_phrase, accounts, risk_ctl, SAFETY_EVENTS_PATH)
                    still_held = [m for m, tr in accounts.items() if tr.ledger.get("entry_hold")]
                    if result.cleared and not still_held and not global_entry_hold(KILL_SWITCH_FILE):
                        st.session_state["ks_message"] = result.message
                        st.rerun()
                    else:
                        st.error(result.message + " Reasons: " + "; ".join(result.problems or
                                                                          ["entry hold still recorded"]))
        with st.expander("Reset paper account"):
            reset_mode = st.selectbox("Account", list(accounts) or [APPROVED], format_func=PAPER_MODE_LABELS.get)
            new_cap = st.number_input("New starting capital (USDT)", 10.0, 1e7, float(paper_settings.initial_capital))
            if st.checkbox("I understand this erases the paper ledger") and st.button("Reset") and \
                    reset_mode in accounts:
                accounts[reset_mode].reset(new_cap)
                st.success(f"Paper account reset ({reset_mode}).")
    except LedgerBusy as exc:
        st.warning(str(exc))
    except Exception as exc:
        show_error("Status panel error", exc)

    st.divider()
    st.subheader("Exchange")
    st.markdown(f"- Live trading: **{'LOCKED' if LIVE_TRADING_LOCKED else 'unlocked'}**\n"
                + (f"- Active exchange: **{venues.venue_label(venues.PAPER_DATA_VENUE)}** (read-only market data for "
                   "paper trading; CoinEx removed)"
                   if venues.active_venues() else "- Active exchange: **none** (CoinEx has been removed)"))


# ================================================================ RESEARCH
def research_section(title: str, read, show) -> None:
    """One read-only research panel; a missing or broken file is said on screen and the other panels still show."""
    st.subheader(title)
    try:
        data = read(STATE_DIR)
    except project_status.ProjectStatusError as exc:
        show_error(f"{title} unavailable", exc)
        return
    if data is None or data == []:
        st.info(f"No output found for '{title}' under {STATE_DIR}.")
        return
    show(data)


def show_health(h: dict) -> None:
    (st.success if h["status"].upper() == "OK" else st.warning)(
        f"Shadow tracker health: **{h['status']}** (checked {h['checked']})")
    for issue in h["open_issues"]:
        st.warning(issue)
    with st.expander("Full health report"):
        st.markdown(h["text"])


def show_shadow(r: dict) -> None:
    st.caption(f"Run {r['run']}, evaluated through UTC day {r['evaluated_through']}. Research only: frozen strategies "
               "tracked forward on new data, no orders and no capital.")
    with st.expander("Full shadow report (T50 and RS3)"):
        st.markdown(r["text"])


def show_cycle(r: dict) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Trials counted", r["trials"])
    c2.metric("Passed the DEV gate", r["passed_dev"])
    c3.metric("Survivors", r["survivors"])
    st.caption(f"Cycle {r['cycle']}. Exploration data only; a survivor would become a candidate for forward shadow "
               "tracking, not a profit claim.")
    with st.expander("Full cycle report"):
        st.markdown(r["text"])


def show_progress(p: dict) -> None:
    {"survivor": st.success, "improving": st.info, "flat": st.warning}.get(p["direction"], st.info)(p["verdict"])
    chart = pd.DataFrame([r for r in p["rows"] if r["best DSR"] is not None]).set_index("trials")
    st.line_chart(chart[["best DSR", "DSR bar"]], height=220)
    st.caption("Best deflated Sharpe ratio (DSR) of all trials so far, by number of trials run, against the bar a "
               "candidate must reach before forward tracking. A rising line means the search is getting closer.")
    with st.expander("Every cycle"):
        st.dataframe(pd.DataFrame(p["rows"]), use_container_width=True, hide_index=True)


def show_shortlist(s: dict) -> None:
    n = len(s["rows"])
    (st.success if s["passed_both"] else st.info if s["passed_usdt"] else st.warning)(
        f"Step 1 (beat holding USDT): **{s['passed_usdt']} of {n}**. Step 2 (also beat holding BTC): "
        f"**{s['passed_both']} of {n}**.")
    if s.get("chart_error"):
        st.warning(f"Shortlist chart not drawn: {s['chart_error']}")
    elif not s.get("chart"):
        st.warning(f"Shortlist chart not drawn: no chart figures were read from {s.get('path', 'the report')}.")
    else:
        fig = px.bar(pd.DataFrame(s["chart"]), x="trial", y="ROI %", color="series", barmode="group",
                     facet_col="window", category_orders={"window": ["DEV", "VAL", "holdout"],
                                                          "series": list(project_status.SHORTLIST_SERIES)},
                     title="Each trial's ROI against holding USDT and BTC (ROI counted in USDT)")
        fig.update_xaxes(title_text="")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Holdout shows the trial against USDT only: the report does not measure BTC on the holdout coins.")
    st.dataframe(pd.DataFrame(s["rows"]), use_container_width=True, hide_index=True)
    st.caption(f"Generated {s['generated']}; USDT held at {s['usdt_apy'] * 100:.1f}% a year. ROI is counted in USDT. "
               "'In coins' is the share of time money was in coins rather than USDT. DEV = 2019-22, VAL = 2023-24. "
               "Research only: a pass makes a candidate for forward shadow tracking, not a profit claim.")


with tab_research:
    st.caption("What the project's research jobs have produced, read from the state folder. Read-only: nothing here "
               "trades or changes a setting.")
    research_section("Shortlist against USDT and BTC", project_status.shortlist_benchmark, show_shortlist)
    research_section("Are we heading in the right direction?", project_status.research_progress, show_progress)
    research_section("Shadow tracking", project_status.shadow_health, show_health)
    research_section("Shadow report", project_status.shadow_report, show_shadow)
    research_section("Automated research", project_status.latest_research_cycle, show_cycle)
    research_section("Forward paper deployments", project_status.forward_deployments,
                     lambda rows: st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True))
