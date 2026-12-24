"""A saved null processed-candle cursor. Real PaperTrader, DATA02/R2 builders, synthetic candles.

test_defect_*: fail on the combined trader 50271f07 and pass on the candidate.  test_control_*: pass on both.
"""
import json

import pytest

from tests.test_cache_boundary_r2 import ENTRY_BAR, acts, hold, private  # noqa: F401 (private is autouse)
from tests.test_trader_time_r2 import Feed, cursor, set_cursor


def crash_history(f):
    """Bar 300 traded far below any stop; a cursor-less replay since entry would sell on it."""
    f.m.df.loc[300, "Low"] = f.m.df.loc[300, "Open"] * 0.3


@pytest.mark.parametrize("has_quote", [True, False])
def test_defect_null_cursor_on_a_held_pair_never_replays_history(tmp_path, has_quote):
    f = Feed(400, 1.0)
    px = f.m.close()
    f.px = px if has_quote else None
    crash_history(f)
    t = f.trader(tmp_path)
    hold(t, px, stop_frac=0.8, age=__import__("datetime").timedelta(hours=10))
    set_cursor(t, None)
    with open(t.ledger_path, encoding="utf-8") as fh:
        assert json.load(fh)["last_bar"] == {"SYN": None}
    out = t.step(["SYN"])
    assert t.ledger["trades"] == [] and "SYN" in t.ledger["positions"] and t.ledger["pending_exits"] == {}, out
    assert "SYN" in t.ledger["last_bar"] and cursor(t) is None          # reported, never rewritten
    if has_quote:
        assert acts(out) == ["HOLD"] and "last processed candle is null" in out[0]["reason"], out
    else:
        assert acts(out) == ["DATA_ERROR", "UNPRICED"] and "last processed candle is null" in t.ledger["unpriced"]["SYN"]["reason"], out


def test_defect_null_cursor_still_allows_a_fresh_quote_stop(tmp_path):
    f = Feed(400, 1.0)
    px = f.m.close()
    f.px = px * 0.5
    t = f.trader(tmp_path)
    hold(t, px)
    set_cursor(t, None)
    out = t.step(["SYN"])
    assert acts(out) == ["SELL"] and out[0]["reason"] == "stop_loss"
    assert cursor(t) is None and "SYN" in t.ledger["last_bar"]


def test_defect_null_cursor_on_a_flat_pair_blocks_entry_and_says_so(tmp_path):
    f = Feed(ENTRY_BAR, 1.0)
    f.px = f.m.close()
    t = f.trader(tmp_path)
    set_cursor(t, None)
    out = t.step(["SYN"])
    assert acts(out) == ["DATA_ERROR"] and "last processed candle is null" in out[0]["reason"]
    assert t.ledger["positions"] == {} and cursor(t) is None and "SYN" in t.ledger["last_bar"]


def test_control_a_pair_never_processed_still_trades(tmp_path):
    f = Feed(ENTRY_BAR, 1.0)
    f.px = f.m.close()
    t = f.trader(tmp_path)
    assert "SYN" not in t.ledger["last_bar"]
    assert acts(t.step(["SYN"])) == ["BUY"] and cursor(t) == f.open_ms(ENTRY_BAR)


def test_control_another_pairs_null_cursor_does_not_affect_this_pair(tmp_path):
    f = Feed(ENTRY_BAR, 1.0)
    f.px = f.m.close()
    t = f.trader(tmp_path)
    t.ledger["last_bar"]["OTHER"] = None
    t.save()
    out = t.step(["SYN"])
    assert acts(out) == ["BUY"] and t.ledger["last_bar"]["OTHER"] is None
