"""paper_section must survive decisions with missing/None reasons and must log malformed decision records."""
import json
import logging

import pandas as pd

from core.forward_reports import paper_section

START = pd.Timestamp("2026-12-01T00:00:00Z")
END = pd.Timestamp("2026-12-02T00:00:00Z")
T = "2026-12-01T12:00:00+00:00"


def _dep(tmp_path, decisions, archive=None, trades=None):
    paper = tmp_path / "paper"
    paper.mkdir()
    (paper / "paper_ledger.json").write_text(json.dumps({
        "initial_capital": 1000.0, "cash": 1000.0, "positions": {}, "last_prices": {},
        "trades": trades or [], "equity_history": [], "decisions": decisions}), encoding="utf-8")
    if archive is not None:
        (paper / "archive").mkdir()
        (paper / "archive" / "decisions.jsonl").write_text(
            "\n".join(json.dumps(a) for a in archive) + "\n", encoding="utf-8")
    return str(tmp_path)


def test_buy_without_reason_does_not_crash(tmp_path):
    out = paper_section(_dep(tmp_path, [{"time": T, "action": "BUY", "pair": "BTC/USDT"}]), START, END)
    assert out["accepted_signals"] == 1
    assert out["rejection_reasons"] == {}
    assert out["risk_limit_events"] == {}
    assert out["malformed_decisions_skipped"] == 0


def test_none_and_long_reasons_are_counted_and_truncated(tmp_path):
    long_reason = "x" * 150
    decs = [{"time": T, "action": "REJECTED", "reason": None},
            {"time": T, "action": "BLOCKED", "reason": long_reason},
            {"time": T, "action": "SKIP"}]
    out = paper_section(_dep(tmp_path, decs), START, END)
    assert out["rejected_signals"] == 3
    assert out["rejection_reasons"] == {"": 2, "x" * 100: 1}
    assert out["risk_limit_events"] == {"x" * 80: 1}


def test_decisions_outside_period_are_ignored(tmp_path):
    decs = [{"time": "2026-11-01T00:00:00+00:00", "action": "BLOCKED", "reason": "old"}]
    out = paper_section(_dep(tmp_path, decs), START, END)
    assert out["risk_limit_events"] == {}
    assert out["decisions_in_period"] == {}


def test_malformed_records_are_logged_and_counted(tmp_path, caplog):
    decs = [{"time": T, "reason": "no action"}, "not a dict", {"time": T, "action": None},
            {"time": T, "action": "BLOCKED", "reason": "limit"}]
    with caplog.at_level(logging.WARNING, logger="core.forward_reports"):
        out = paper_section(_dep(tmp_path, decs), START, END)
    assert out["malformed_decisions_skipped"] == 3
    assert out["risk_limit_events"] == {"limit": 1}
    msgs = [r.getMessage() for r in caplog.records]
    assert sum("forward_reports.paper_section" in m for m in msgs) == 3
    assert any("not a dict" in m for m in msgs)


def test_archive_and_ledger_decisions_are_combined(tmp_path):
    dep = _dep(tmp_path, [{"time": T, "action": "BLOCKED", "reason": "a"}],
               archive=[{"time": T, "action": "BLOCKED", "reason": "a"}])
    out = paper_section(dep, START, END)
    assert out["risk_limit_events"] == {"a": 2}


def test_missing_ledger_reports_note(tmp_path):
    assert paper_section(str(tmp_path), START, END) == {"note": "no paper ledger"}


def _trade(exit_time, pnl=10.0, **kw):
    t = {"pair": "BTC/USDT", "pnl": pnl, "fees": 1.0, "r_multiple": 0.5, **kw}
    if exit_time is not ...:
        t["exit_time"] = exit_time
    return t


def test_invalid_and_missing_exit_time_trades_are_skipped_and_logged(tmp_path, caplog):
    trades = [_trade(T), _trade("not-a-timestamp", pnl=999.0), _trade(..., pnl=555.0)]
    with caplog.at_level(logging.WARNING, logger="core.forward_reports"):
        out = paper_section(_dep(tmp_path, [], trades=trades), START, END)
    assert out["closed_trades_in_period"] == 1
    assert out["realised_pnl_in_period"] == 10.0
    assert out["fees_in_period"] == 1.0
    assert out["malformed_trades_skipped"] == 2
    msgs = [r.getMessage() for r in caplog.records if "exit_time" in r.getMessage()]
    assert len(msgs) == 2
    assert any("not-a-timestamp" in m for m in msgs)
    assert any("exit_time=None" in m for m in msgs)


def test_only_invalid_trades_reports_zero_closed(tmp_path):
    trades = [_trade("garbage"), _trade(None)]
    out = paper_section(_dep(tmp_path, [], trades=trades), START, END)
    assert out["closed_trades_in_period"] == 0
    assert out["realised_pnl_in_period"] == 0.0
    assert out["malformed_trades_skipped"] == 2


def test_trades_outside_period_excluded_but_counted_all_time(tmp_path):
    trades = [_trade(T, pnl=5.0), _trade("2026-11-01T00:00:00+00:00", pnl=7.0)]
    out = paper_section(_dep(tmp_path, [], trades=trades), START, END)
    assert out["closed_trades_in_period"] == 1
    assert out["realised_pnl_in_period"] == 5.0
    assert out["malformed_trades_skipped"] == 0
    assert out["all_time"]["evidence"]["n"] == 2


def test_non_dict_trade_records_are_skipped_and_logged(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="core.forward_reports"):
        out = paper_section(_dep(tmp_path, [], trades=[_trade(T), "junk", 42]), START, END)
    assert out["closed_trades_in_period"] == 1
    assert out["malformed_trades_skipped"] == 2
    assert any("not dicts" in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------- entry slippage vs ask
def _buy(**kw):
    return {"time": T, "action": "BUY", "pair": "BTC/USDT", **kw}


def _slip(tmp_path, caplog, decs):
    with caplog.at_level(logging.WARNING, logger="core.forward_reports"):
        out = paper_section(_dep(tmp_path, decs), START, END)
    msgs = [r.getMessage() for r in caplog.records if "entry slippage" in r.getMessage()]
    return out, msgs


def test_slippage_valid_rows_mean_in_bps(tmp_path, caplog):
    out, msgs = _slip(tmp_path, caplog, [_buy(price=101.0, ask=100.0), _buy(price=100.0, ask=100.0)])
    assert abs(out["entry_slippage_vs_ask_bps_mean"] - 50.0) < 1e-9
    assert out["entry_slippage_rows_excluded"] == 0
    assert msgs == []


def test_slippage_zero_ask_is_none_not_inf(tmp_path, caplog):
    out, msgs = _slip(tmp_path, caplog, [_buy(price=100.0, ask=0)])
    assert out["entry_slippage_vs_ask_bps_mean"] is None
    assert out["entry_slippage_rows_excluded"] == 1
    assert len(msgs) == 1 and "excluded 1 of 1" in msgs[0]
    json.dumps(out, allow_nan=False)  # no Infinity/NaN leaks into the report


def test_slippage_none_ask_and_none_price_do_not_raise(tmp_path, caplog):
    out, msgs = _slip(tmp_path, caplog, [_buy(price=100.0, ask=None), _buy(price=None, ask=None)])
    assert out["entry_slippage_vs_ask_bps_mean"] is None
    assert out["entry_slippage_rows_excluded"] == 2
    assert len(msgs) == 1


def test_slippage_missing_price_column_is_none_and_logged(tmp_path, caplog):
    out, msgs = _slip(tmp_path, caplog, [_buy(ask=100.0), _buy(ask=0)])
    assert out["entry_slippage_vs_ask_bps_mean"] is None
    assert out["entry_slippage_rows_excluded"] == 2
    assert len(msgs) == 1 and "no 'price' column" in msgs[0]


def test_slippage_mixed_rows_use_only_valid(tmp_path, caplog):
    decs = [_buy(price=100.2, ask=100.0), _buy(price=100.0, ask=0), _buy(price=None, ask=100.0),
            _buy(price="bad", ask=100.0), _buy(price=100.0, ask=-5), _buy(price=100.0)]
    out, msgs = _slip(tmp_path, caplog, decs)
    assert abs(out["entry_slippage_vs_ask_bps_mean"] - 20.0) < 1e-6
    assert out["entry_slippage_rows_excluded"] == 5
    assert len(msgs) == 1 and "excluded 5 of 6" in msgs[0]


def test_slippage_absent_when_no_ask_recorded(tmp_path, caplog):
    out, msgs = _slip(tmp_path, caplog, [_buy(price=100.0)])
    assert "entry_slippage_vs_ask_bps_mean" not in out
    assert msgs == []
