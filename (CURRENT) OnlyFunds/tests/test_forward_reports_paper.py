"""paper_section must survive decisions with missing/None reasons and must log malformed decision records."""
import json
import logging

import pandas as pd

from core.forward_reports import paper_section

START = pd.Timestamp("2026-12-01T00:00:00Z")
END = pd.Timestamp("2026-12-02T00:00:00Z")
T = "2026-12-01T12:00:00+00:00"


def _dep(tmp_path, decisions, archive=None):
    paper = tmp_path / "paper"
    paper.mkdir()
    (paper / "paper_ledger.json").write_text(json.dumps({
        "initial_capital": 1000.0, "cash": 1000.0, "positions": {}, "last_prices": {},
        "trades": [], "equity_history": [], "decisions": decisions}), encoding="utf-8")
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
