"""Plotly chart builders for the Streamlit UI (no Streamlit calls here)."""
from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)

UP, DOWN = "#26a69a", "#ef5350"


def _x(df: pd.DataFrame):
    return df["timestamp"] if "timestamp" in df.columns else df.index


def _has_rows(sig, chart: str, what: str, fig: go.Figure) -> bool:
    """True when ``sig`` has rows to draw. Otherwise logs it and writes "No data" on ``fig``, so an empty chart explains itself."""
    if sig is not None and len(sig):
        return True
    logger.warning("core.dashboard.%s: no signal rows for %s (sig is %s)", chart, what, "None" if sig is None else "empty")
    fig.add_annotation(text="No data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    return False


def price_chart(sig: pd.DataFrame, pair: str, trades: Optional[pd.DataFrame] = None, height: int = 720) -> go.Figure:
    """Candles + EMAs + Bollinger, with RSI and MACD panels. ``sig`` = generate_signals output."""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03,
                        subplot_titles=(pair, "RSI", "MACD"))
    has_data = _has_rows(sig, "price_chart", pair, fig)
    if has_data:
        x = _x(sig)
        fig.add_trace(go.Candlestick(x=x, open=sig["Open"], high=sig["High"], low=sig["Low"], close=sig["Close"],
                                     name="Price", increasing_line_color=UP, decreasing_line_color=DOWN), 1, 1)
        for col, color in (("ema_fast", "#f5a623"), ("ema_slow", "#4a90e2"), ("ema_trend", "#9b59b6")):
            if col in sig:
                fig.add_trace(go.Scatter(x=x, y=sig[col], name=col, line=dict(width=1, color=color)), 1, 1)
        if "bb_upper" in sig:
            fig.add_trace(go.Scatter(x=x, y=sig["bb_upper"], name="BB upper", line=dict(width=0.8, color="gray", dash="dot")), 1, 1)
            fig.add_trace(go.Scatter(x=x, y=sig["bb_lower"], name="BB lower", line=dict(width=0.8, color="gray", dash="dot"),
                                     fill="tonexty", fillcolor="rgba(128,128,128,0.08)"), 1, 1)
        if "entry" in sig:
            e = sig[sig["entry"]]
            fig.add_trace(go.Scatter(x=_x(e), y=e["Low"] * 0.998, mode="markers", name="entry signal",
                                     marker=dict(symbol="triangle-up", size=8, color=UP)), 1, 1)
    if trades is not None and len(trades):
        fig.add_trace(go.Scatter(x=_equity_times(trades["entry_time"], "price_chart"), y=trades["entry_price"], mode="markers",
                                 name="buy", marker=dict(symbol="circle", size=9, color="#2ecc71",
                                                         line=dict(width=1, color="black"))), 1, 1)
        fig.add_trace(go.Scatter(x=_equity_times(trades["exit_time"], "price_chart"), y=trades["exit_price"], mode="markers",
                                 name="sell", text=trades["exit_reason"],
                                 marker=dict(symbol="x", size=9, color="#e74c3c")), 1, 1)
    if has_data:
        fig.add_trace(go.Scatter(x=x, y=sig["rsi"], name="RSI", line=dict(width=1, color="#f39c12")), 2, 1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line=dict(width=0.6, dash="dash", color="gray"), row=2, col=1)
    if has_data:
        fig.add_trace(go.Bar(x=x, y=sig["macd_hist"], name="MACD hist",
                             marker_color=[UP if v >= 0 else DOWN for v in sig["macd_hist"].fillna(0)]), 3, 1)
        fig.add_trace(go.Scatter(x=x, y=sig["macd"], name="MACD", line=dict(width=1, color="#3498db")), 3, 1)
        fig.add_trace(go.Scatter(x=x, y=sig["macd_signal"], name="Signal", line=dict(width=1, color="#e67e22")), 3, 1)
    fig.update_layout(height=height, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.04, x=0))
    return fig


def paper_equity_frame(history) -> pd.DataFrame:
    """Validate a paper ledger's ``equity_history`` and return it as a chartable frame.

    Returns columns time (UTC datetime), equity (float), peak (running max) and drawdown_pct
    (<= 0, percent below the running peak), sorted by time. An empty list gives an empty frame
    with those columns. Raises ValueError naming the bad row indexes and the condition when
    ``history`` is not a list or any row is malformed; nothing is dropped silently.
    """
    cols = ["time", "equity", "peak", "drawdown_pct"]
    if not isinstance(history, list):
        raise ValueError(f"paper_equity_frame: equity_history must be a list, got {type(history).__name__}")
    if not history:
        return pd.DataFrame(columns=cols)
    problems: dict[str, list[int]] = {}
    times, values = [], []
    for i, row in enumerate(history):
        if not isinstance(row, dict) or "time" not in row or "equity" not in row:
            problems.setdefault("not a dict with 'time' and 'equity'", []).append(i)
            continue
        t = pd.to_datetime(row["time"], errors="coerce", utc=True) if isinstance(row["time"], str) else pd.NaT
        if pd.isna(t):
            problems.setdefault("time is not a parseable ISO timestamp", []).append(i)
        eq = row["equity"]
        if isinstance(eq, bool) or not isinstance(eq, (int, float)):
            problems.setdefault("equity is not a number", []).append(i)
        elif not math.isfinite(eq) or eq < 0:
            problems.setdefault("equity is not a finite non-negative number", []).append(i)
        times.append(t)
        values.append(eq)
    if problems:
        detail = "; ".join(f"{cond}: rows {idx[:20]}{' ...' if len(idx) > 20 else ''}"
                           for cond, idx in problems.items())
        raise ValueError(f"paper_equity_frame: {sum(map(len, problems.values()))} malformed equity_history "
                         f"row(s) of {len(history)}: {detail}")
    df = pd.DataFrame({"time": times, "equity": [float(v) for v in values]})
    df = df.sort_values("time", kind="stable").reset_index(drop=True)
    df["peak"] = df["equity"].cummax()
    # A zero peak (account always at 0) has no drawdown to measure; report 0 rather than dividing by zero.
    df["drawdown_pct"] = [(e / p - 1.0) * 100.0 if p > 0 else 0.0 for e, p in zip(df["equity"], df["peak"])]
    return df[cols]


def _equity_times(times: pd.Series, chart: str = "equity_chart") -> pd.Series:
    """``times`` as UTC timestamps. Raises ValueError naming the column and rows (by position) that
    are missing or unparseable: plotly would drop those points from the chart without saying so."""
    # format="mixed" parses each value on its own; otherwise valid times unlike the first one become NaT.
    x = pd.to_datetime(times, errors="coerce", utc=True, format="mixed")
    bad = [i for i, is_bad in enumerate(x.isna()) if is_bad]
    if bad:
        raise ValueError(f"{chart}: {len(bad)} of {len(times)} value(s) in column {times.name!r} are missing or "
                         f"not a parseable timestamp: rows {bad[:20]}{' ...' if len(bad) > 20 else ''}, "
                         f"first bad value {times.iloc[bad[0]]!r}")
    return x


def _finite_numbers(frame: pd.DataFrame, col: str) -> pd.Series:
    """Returns ``frame[col]`` as validated float64 values, so numeric strings are plotted and compared as numbers
    (a raw '20' > '100' would give a wrong peak, and mixed int/str makes cummax raise TypeError).

    Raises ValueError naming ``col`` and the rows (by position) that are missing, not numeric or not finite:
    cummax skips NaN and plotly drops it without a word."""
    if col not in frame.columns:
        raise ValueError(f"equity_chart: column {col!r} is missing; columns {list(frame.columns)}")
    values = frame[col]
    numbers = pd.to_numeric(values.where(~values.map(lambda v: isinstance(v, bool))), errors="coerce").astype("float64")
    bad = [i for i, ok in enumerate(np.isfinite(numbers.to_numpy())) if not ok]
    if bad:
        raise ValueError(f"equity_chart: {len(bad)} of {len(values)} value(s) in column {col!r} are missing, not numeric "
                         f"or not finite: rows {bad[:20]}{' ...' if len(bad) > 20 else ''}, first bad value "
                         f"{values.iloc[bad[0]]!r}")
    return numbers


def equity_chart(equity: pd.DataFrame, title: str = "Equity", x_col: str = "time") -> go.Figure:
    """Equity and running peak; also a drawdown panel when ``equity`` has a ``drawdown_pct`` column.

    Raises ValueError when ``equity`` is not a DataFrame or ``x_col`` holds a missing or unparseable time.
    """
    if not isinstance(equity, pd.DataFrame):
        raise ValueError(f"equity_chart: equity must be a DataFrame, got {type(equity).__name__}")
    with_dd = "drawdown_pct" in equity.columns
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05) \
        if with_dd else go.Figure()
    pos = dict(row=1, col=1) if with_dd else {}
    if not len(equity):
        logger.warning("core.dashboard.equity_chart: no equity rows for %s (columns %s)", title, list(equity.columns))
        fig.add_annotation(text="No data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
    else:
        # Without x_col the index is the x axis, as before (a backtest's bar numbers are a valid axis).
        x = _equity_times(equity[x_col]) if x_col in equity else equity.index
        numbers = {col: _finite_numbers(equity, col) for col in (("equity", "drawdown_pct") if with_dd else ("equity",))}
        fig.add_trace(go.Scatter(x=x, y=numbers["equity"], name="equity", line=dict(color="#2980b9")), **pos)
        peak = numbers["equity"].cummax()
        fig.add_trace(go.Scatter(x=x, y=peak, name="peak", line=dict(color="gray", width=0.8, dash="dot")), **pos)
        if with_dd:
            fig.add_trace(go.Scatter(x=x, y=numbers["drawdown_pct"], name="drawdown %", fill="tozeroy",
                                     line=dict(color=DOWN, width=1)), row=2, col=1)
    fig.update_layout(title=title, height=420 if with_dd else 320, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def signal_chart(sig: pd.DataFrame, threshold: float) -> go.Figure:
    fig = go.Figure()
    if _has_rows(sig, "signal_chart", f"threshold {threshold}", fig):
        x = _x(sig)
        fig.add_trace(go.Scatter(x=x, y=sig["signal"], name="signal", line=dict(color="#8e44ad")))
        fig.add_trace(go.Scatter(x=x, y=sig["confidence"], name="confidence", line=dict(color="#16a085", width=1)))
    fig.add_hline(y=threshold, line=dict(dash="dash", color=UP))
    fig.update_layout(height=250, margin=dict(l=10, r=10, t=20, b=10), yaxis=dict(range=[-1, 1]))
    return fig
