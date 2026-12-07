"""Screen fixed daily breakout rules on local Binance candles, without writing state.

Run from the app folder: python -m research.offline_screen
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from core.history import DEFAULT_UNIVERSE, load_dataset
from core.indicators import add_indicators
from core.risk_manager import RiskLimits
from research.portfolio import Costs, simulate, stats


CANDIDATES = ((40, 20), (50, 25), (60, 30), (90, 45))
WINDOWS = (("2019-01-01", "2023-01-01"), ("2023-01-01", "2025-01-01"))
FROZEN = Path(__file__).resolve().parent / "shadow" / "FROZEN.json"


def screen(universe, frozen):
    risk = frozen["risk_conservative"]
    fees = frozen["costs"]
    capital = risk["portfolio_capital_usdt"]
    limits = RiskLimits.from_mapping(risk, min_notional=1.0, kill_switch_file="",
                                    max_cost_to_risk=fees["max_cost_to_risk"])
    base = Costs(fees["fee_per_side"], fees["slippage"], fees["stop_slippage"])
    stress = replace(base, fee=2 * base.fee, slip=2 * base.slip, stop_slip=2 * base.stop_slip)

    frames, atr = {}, {}
    for pair in universe:
        candles = load_dataset(pair, interval="1d")
        candles = candles.loc[candles["timestamp"] < WINDOWS[-1][1]].set_index("timestamp")
        if candles.empty:
            raise ValueError(f"No exploration candles for {pair}")
        frames[pair] = candles[["Open", "High", "Low", "Close", "Volume"]]
        atr[pair] = add_indicators(candles)["ATR"]

    closes = {pair: frame["Close"] for pair, frame in frames.items()}
    results = []
    for entry_days, exit_days in CANDIDATES:
        entries = {pair: close > close.rolling(entry_days).max().shift(1) for pair, close in closes.items()}
        exits = {pair: close < close.rolling(exit_days).min().shift(1) for pair, close in closes.items()}
        periods = []
        for start, end in WINDOWS:
            scenarios = {}
            for label, costs in (("Base", base), ("2x costs", stress)):
                result = simulate(frames, entries, exits, atr, start, end, limits, costs,
                                  capital=capital, vol_cap=fees["volume_cap_of_prev_bar"])
                scenarios[label] = stats(result, capital)
            periods.append(scenarios)
        results.append((entry_days, exit_days, periods))
    return sorted(results, key=lambda row: min(period["2x costs"]["total_return_pct"] for period in row[2]),
                  reverse=True)


def print_results(results):
    print("| Breakout / exit days | Window | Costs | Return | Max drawdown | Closed trades | Halt date |")
    print("|---|---|---|---:|---:|---:|---|")
    for entry_days, exit_days, periods in results:
        for (start, end), period in zip(WINDOWS, periods):
            for label, metrics in period.items():
                print(f"| {entry_days}/{exit_days} | {start[:4]}-{int(end[:4]) - 1} | {label} | "
                      f"{metrics['total_return_pct']:+.2f}% | {metrics['max_dd_pct']:.2f}% | "
                      f"{metrics['trades']} | {metrics['halted_on']} |")


def main():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    other_pairs = [pair for pair in frozen["strategies"]["T50"]["universe"] if pair not in DEFAULT_UNIVERSE]
    baskets = (("Original nine pairs", DEFAULT_UNIVERSE), ("Separate 16-pair basket", other_pairs))
    reports = [(name, pairs, screen(pairs, frozen)) for name, pairs in baskets]
    fee = frozen["costs"]["fee_per_side"]

    print("# OnlyFunds offline breakout screen\n")
    print("Historical exploration only. Both baskets and time windows have been examined before. "
          "These results are ineligible for live approval.\n")
    print("The screen uses checksum-verified Binance daily candles. Each window starts flat with a fresh "
          "Conservative account. Signals fill at the next open. The simulator uses a fixed 3-ATR stop "
          "and a permanent drawdown halt. It closes any remaining positions at the window end. "
          f"The base fee is {fee:.2%} per side. Stress doubles the fee and both slippage assumptions.\n")
    print("Each basket is ranked by the weaker of its two stressed returns. The 50/25 rule is the T50 reference.")
    for name, pairs, results in reports:
        print(f"\n## {name}\n\n{', '.join(pairs)}\n")
        print_results(results)


if __name__ == "__main__":
    main()
