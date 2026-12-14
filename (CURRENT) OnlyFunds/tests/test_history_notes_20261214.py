"""Market tab missing-candle messages (installed 14 Dec with the backlog batch): the pure market_data_notes cases of
the market-history display pack, unchanged. The functions are read from this app's main.py (a Streamlit script, so it
is not imported). Offline."""
import ast
import logging
import os

import pandas as pd
import pytest

CANDIDATE_SOURCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main.py")
NOT_CHECKED = "Could not check this chart for missing candles."


def note_logs(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("main.market_data_notes:")]


# ------------------------------------------------------------------------- exact rendered list (market_data_notes)
def load_notes():
    tree = ast.parse(open(CANDIDATE_SOURCE, encoding="utf-8").read())
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in
                                     ("_whole", "_history_problem", "market_data_notes"))
            or (isinstance(n, ast.Assign) and [getattr(t, "id", "") for t in n.targets] == ["HISTORY_GAP_REASONS"])]
    assert len(keep) == 4
    ns = {"pd": pd, "log": logging.getLogger("onlyfunds.ui")}
    exec(compile(ast.Module(body=keep, type_ignores=[]), CANDIDATE_SOURCE, "exec"), ns)
    return ns


NS = load_notes()
notes = NS["market_data_notes"]


def frame(history=..., n=5):
    df = pd.DataFrame({"timestamp": pd.date_range("2026-12-01", periods=n, freq="h", tz="UTC"), "Close": 1.0})
    if history is not ...:
        df.attrs["history"] = history
    return df


def good(**over):
    h = {"complete": True, "missing_bars": 0, "gaps": [],
         "rows": {"exchange_latest": 3, "exchange_recovered": 0, "saved": 2},
         "saved": True, "replaced": 0, "recovery": {"status": "complete", "reason": ""}}
    h.update(over)
    return h


GAP = [[1, 2, 2]]
DAMAGED = {
    "text": "complete", "none": None, "empty": {}, "list": [True],
    "complete_text": good(complete="yes"), "complete_int": good(complete=1),
    "missing_negative": good(missing_bars=-1), "missing_bool": good(missing_bars=False),
    "missing_float": good(missing_bars=0.0), "gaps_text": good(gaps="none"),
    "complete_with_missing": good(missing_bars=2, gaps=GAP), "complete_with_listed_gap": good(gaps=GAP),
    "incomplete_with_zero": good(complete=False), "incomplete_without_gaps": good(complete=False, missing_bars=2),
    "rows_text": good(rows="5"), "rows_key_missing": good(rows={"exchange_latest": 3, "saved": 2}),
    "rows_negative": good(rows={"exchange_latest": 6, "exchange_recovered": -1, "saved": 0}),
    "rows_float": good(rows={"exchange_latest": 3.0, "exchange_recovered": 0, "saved": 2}),
    "rows_more_than_loaded": good(rows={"exchange_latest": 3, "exchange_recovered": 1, "saved": 2}),
    "rows_fewer_than_loaded": good(rows={"exchange_latest": 3, "exchange_recovered": 0, "saved": 1}),
}


@pytest.mark.parametrize("name", sorted(DAMAGED))
def test_damaged_details_are_never_trusted(name, caplog):
    caplog.set_level(logging.WARNING)
    assert notes(frame(DAMAGED[name]), "exchange", "BTCUSDT 1h") == [("warning", NOT_CHECKED)]
    logged = note_logs(caplog)
    assert len(logged) == 1 and logged[0].startswith("main.market_data_notes: BTCUSDT 1h: missing candles not checked: ")
    assert len(logged[0]) < 300


@pytest.mark.parametrize("history,reason", [
    ({"complete": None, "reason": "candle times are not whole milliseconds; gaps unknown"},
     "candle times are not whole milliseconds; gaps unknown"),
    ({"complete": None}, "no reason given"),
    ({"complete": None, "reason": "x" * 999}, "x" * 200),
])
def test_unknown_details_say_not_checked_and_log_the_reason(history, reason, caplog):
    caplog.set_level(logging.WARNING)
    assert notes(frame(history), "exchange", "ETHUSDT 4h") == [("warning", NOT_CHECKED)]
    assert note_logs(caplog) == [f"main.market_data_notes: ETHUSDT 4h: missing candles not checked: {reason}"]


def test_verified_zero_and_singular_counts(caplog):
    caplog.set_level(logging.WARNING)
    assert notes(frame(good()), "exchange", "c") == [("caption", "No gaps among the 5 loaded candles.")]
    filled = good(rows={"exchange_latest": 3, "exchange_recovered": 1, "saved": 1})
    assert notes(frame(filled), "exchange", "c") == [("info", "Filled 1 missing closed candle in this chart from the exchange."),
                                                     ("caption", "No gaps among the 5 loaded candles.")]
    one = good(complete=False, missing_bars=1, gaps=[[7, 7, 1]], recovery={"status": "partial"})
    assert notes(frame(one), "exchange", "c") == [
        ("warning", "This chart has gaps: 1 closed candle is missing; the exchange has not supplied them.")]
    assert note_logs(caplog) == []


@pytest.mark.parametrize("status", sorted(NS["HISTORY_GAP_REASONS"]))
def test_each_recovery_status_gives_its_plain_reason(status, caplog):
    caplog.set_level(logging.WARNING)
    h = good(complete=False, missing_bars=2, gaps=GAP, recovery={"status": status, "reason": "technical"})
    assert notes(frame(h), "exchange", "c") == [
        ("warning", f"This chart has gaps: 2 closed candles are missing; {NS['HISTORY_GAP_REASONS'][status]}.")]
    assert note_logs(caplog) == []


@pytest.mark.parametrize("recovery,shown", [({"status": "complete"}, "'complete'"), ({"status": "new"}, "'new'"),
                                            ({}, "None"), ({"status": 3}, "3"), ("broken", "unreadable (str)"),
                                            (None, "unreadable (NoneType)")])
def test_gaps_without_a_known_reason_are_still_shown_and_logged(recovery, shown, caplog):
    caplog.set_level(logging.WARNING)
    h = good(complete=False, missing_bars=2, gaps=GAP, recovery=recovery)
    assert notes(frame(h), "exchange", "SOLUSDT 1h") == [("warning", "This chart has gaps: 2 closed candles are missing.")]
    assert note_logs(caplog) == [f"main.market_data_notes: SOLUSDT 1h: 2 candle(s) missing; recovery status {shown} "
                                 f"gives no reason"]
