"""DATA02 R2: processed-candle cursor and unusable time columns. Real PaperTrader, R1 builders, synthetic candles.

test_control_*    pass on R1 and R2.
test_defect_*     fail on R1 and pass on R2.
test_message_*    R1 already refused these; R2 additionally names the row or field (some fail on R1 on the wording only).
"""
import logging
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

import core.paper_trader as PT
from tests.test_cache_boundary_r2 import ENTRY_BAR, STEP, Market, acts, hold, make, private, quote  # noqa: F401 (private is autouse)


class Feed:
    """Serves bar ``i`` of one synthetic market under one clock that never runs backwards; ``px`` is the bid (None: feed down)."""
    def __init__(self, i, px):
        self.m, self.px, self.clock = Market(i=i), px, None
        self.tick()

    def tick(self):
        self.clock = max(self.clock or self.m.now(), self.m.now()) + timedelta(seconds=1)

    def show(self, i):
        self.m.i = i
        self.tick()

    def quote(self, pair):
        if self.px is None:
            raise ConnectionError("quote feed down")
        return quote(self.px)(pair)

    def trader(self, tmp_path, **kw):
        return make(tmp_path, self.m, now_fn=lambda: self.clock, **dict({"quote_fn": self.quote}, **kw))

    def open_ms(self, i):
        return int(self.m.df["created_at"].iloc[i])


def cursor(t):
    return t.ledger["last_bar"].get("SYN")


def set_cursor(t, value):
    t.ledger["last_bar"]["SYN"] = value
    t.save()


# ------------------------------------------------------------------ cursor
def test_defect_old_new_old_new_never_replays_a_bar_under_a_raised_stop(tmp_path):
    f = Feed(399, 1.0)
    f.m.df.loc[400, "Low"] = f.m.df.loc[400, "Open"] * 0.90          # below the stop that is only raised later
    f.px = f.m.close()
    t = f.trader(tmp_path)
    hold(t, f.px, stop_frac=0.80)
    t.step(["SYN"])
    f.show(400)
    t.step(["SYN"])
    assert cursor(t) == f.open_ms(400) and "SYN" in t.ledger["positions"]
    t.ledger["positions"]["SYN"]["stop_loss"] = f.px * 0.97
    t.save()
    for i in (399, 400, 398, 400, 399, 400):
        f.show(i)
        out = t.step(["SYN"])
        assert "SELL" not in acts(out) and cursor(t) == f.open_ms(400), (i, out)
        assert t.ledger["trades"] == [] and t.ledger["pending_exits"] == {} and t.ledger["unpriced"] == {}
    f.m.df.loc[401, "Low"] = f.px * 0.5                             # a genuinely newer bar is still replayed, once
    f.show(401)
    out = t.step(["SYN"])
    assert acts(out) == ["SELL"] and cursor(t) == f.open_ms(401) and len(t.ledger["trades"]) == 1


def test_control_bars_missed_between_snapshots_are_replayed_once(tmp_path):
    f = Feed(399, 1.0)
    f.px = f.m.close()
    t = f.trader(tmp_path)
    hold(t, f.px, stop_frac=0.8)
    t.step(["SYN"])
    f.m.df.loc[400, "Low"] = f.px * 0.5
    f.show(402)
    assert acts(t.step(["SYN"])) == ["SELL"] and cursor(t) == f.open_ms(402)
    assert len(t.ledger["trades"]) == 1


def test_defect_an_older_snapshot_cannot_enable_a_duplicate_entry(tmp_path):
    f = Feed(ENTRY_BAR, 1.0)
    f.px = f.m.close()
    t = f.trader(tmp_path)
    assert acts(t.step(["SYN"])) == ["BUY"]
    f.show(ENTRY_BAR - 1)
    t.step(["SYN"])
    f.px *= 0.5
    f.tick()
    assert acts(t.step(["SYN"])) == ["SELL"]
    f.show(ENTRY_BAR)
    f.px = f.m.close()
    out = t.step(["SYN"])
    assert "BUY" not in acts(out) and t.ledger["positions"] == {} and cursor(t) == f.open_ms(ENTRY_BAR), out


@pytest.mark.parametrize("held", [False, True])
def test_defect_older_snapshot_is_reported_and_changes_nothing(tmp_path, held, caplog):
    f = Feed(400, 1.0)
    f.px = f.m.close()
    missed = []
    t = f.trader(tmp_path, on_rejected=missed.append)
    if held:
        hold(t, f.px)
    set_cursor(t, f.open_ms(400))
    f.m.df.loc[399, "Low"] = f.px * 0.01
    f.show(399)
    with caplog.at_level(logging.ERROR):
        out = t.step(["SYN"])
    assert acts(out) == ["HOLD" if held else "DATA_ERROR"], out
    for w in ("candles for SYN 5m", "row 399", f"timestamp {f.open_ms(399)}", f"older than the last processed candle {f.open_ms(400)}"):
        assert w in out[0]["reason"], out
    assert any("candles refused" in r.getMessage() for r in caplog.records)
    assert len(t.ledger["positions"]) == held and t.ledger["trades"] == [] and missed == []
    assert t.ledger["pending_entry_quotes"] == {} and t.ledger["pending_exits"] == {}
    t.reload()
    assert cursor(t) == f.open_ms(400)


@pytest.mark.parametrize("move,reason", [(0.9, "stop_loss"), (1.6, "take_profit")])
def test_defect_older_snapshot_keeps_fresh_quote_exits_and_the_cursor(tmp_path, move, reason):
    f = Feed(400, 1.0)
    px = f.m.close()
    f.px = px * move
    t = f.trader(tmp_path)
    hold(t, px)
    set_cursor(t, f.open_ms(400))
    f.show(399)
    out = t.step(["SYN"])
    assert acts(out) == ["SELL"] and out[0]["reason"] == reason
    slip = t.settings.stop_slippage_pct if reason == "stop_loss" else t.settings.slippage_pct
    assert t.ledger["trades"][0]["exit_price"] == pytest.approx(px * move * (1 - slip), rel=1e-9) and t.reconcile() == []
    assert cursor(t) == f.open_ms(400)


@pytest.mark.parametrize("has_feed", [False, True])
def test_defect_older_snapshot_without_a_quote_is_unpriced_never_priced_from_the_old_candle(tmp_path, has_feed):
    f = Feed(400, 1.0)
    px = f.m.close()
    f.px = None
    t = f.trader(tmp_path, **({} if has_feed else {"quote_fn": None}))
    hold(t, px)
    set_cursor(t, f.open_ms(400))
    f.m.df.loc[399, ["Low", "Close"]] = px * 0.5
    f.show(399)                          # not stale, so R1 used its close as a price
    out = t.step(["SYN"])
    assert acts(out) == ["DATA_ERROR", "UNPRICED"], out
    assert "older than the last processed candle" in t.ledger["unpriced"]["SYN"]["reason"]
    assert t.ledger["last_prices"]["SYN"] == px and t.ledger["price_info"]["SYN"]["source"] == "test"
    assert cursor(t) == f.open_ms(400) and t.ledger["trades"] == [] and t.ledger["pending_exits"] == {}


@pytest.mark.parametrize("has_quote", [False, True])
def test_defect_pending_exit_on_an_older_snapshot(tmp_path, has_quote):
    f = Feed(400, 1.0)
    px = f.m.close()
    f.px = px * 0.99 if has_quote else None
    t = f.trader(tmp_path)
    hold(t, px)
    t.ledger["pending_exits"]["SYN"] = "stop_loss"
    set_cursor(t, f.open_ms(400))
    f.show(399)
    out = t.step(["SYN"])
    assert cursor(t) == f.open_ms(400)
    if has_quote:
        assert acts(out) == ["SELL"] and out[0]["reason"] == "retry:stop_loss"
    else:
        assert acts(out) == ["DATA_ERROR", "UNPRICED"] and t.ledger["pending_exits"] == {"SYN": "stop_loss"}


def test_control_equal_snapshot_keeps_normal_quote_management_and_recovery(tmp_path):
    f = Feed(400, 1.0)
    px = f.px = f.m.close()
    t = f.trader(tmp_path)
    hold(t, px, stop_frac=0.8)
    t.step(["SYN"])
    f.tick()
    assert acts(t.step(["SYN"])) == []                  # same bar, quote inside the levels: nothing new to decide
    f.px = None
    f.clock += timedelta(milliseconds=3 * STEP)         # stale candle, no quote
    assert acts(t.step(["SYN"])) == ["UNPRICED"]
    f.px = px
    assert acts(t.step(["SYN"])) == ["PRICED"] and t.ledger["unpriced"] == {}
    f.px = px * 0.5
    assert acts(t.step(["SYN"])) == ["SELL"] and cursor(t) == f.open_ms(400)


def test_control_flat_quote_recovery_survives_an_older_snapshot(tmp_path):
    f = Feed(ENTRY_BAR, 1.0)
    px, f.px = f.m.close(), None
    t = f.trader(tmp_path)
    assert acts(t.step(["SYN"])) == ["DATA_STALE"]
    pending, rec = dict(t.ledger["pending_entry_quotes"]), dict(t.ledger["pending_entry_records"])
    assert pending == {"SYN": f.open_ms(ENTRY_BAR)}
    f.px = px
    f.show(ENTRY_BAR - 1)
    assert "BUY" not in acts(t.step(["SYN"]))
    assert t.ledger["pending_entry_quotes"] == pending and t.ledger["pending_entry_records"] == rec
    f.show(ENTRY_BAR)
    assert acts(t.step(["SYN"])) == ["BUY"] and t.ledger["pending_entry_quotes"] == {}


BAD_CURSOR = {"text": "1795240800000", "fraction": 1795240800000.5, "nan": float("nan"), "bool": True, "list": [1], "negative": -1}


@pytest.mark.parametrize("held", [False, True])
@pytest.mark.parametrize("name", sorted(BAD_CURSOR))
def test_defect_bad_saved_cursor_is_reported_kept_and_does_not_block_the_exit(tmp_path, name, held):
    f = Feed(400, 1.0)
    px = f.m.close()
    f.px = px * 0.9
    t = f.trader(tmp_path)
    if held:
        hold(t, px)
    set_cursor(t, BAD_CURSOR[name])
    problem = t._candle_problem(f.m.klines("SYN", "5m", 400), "SYN")
    assert "last processed candle" in problem and "not a whole non-negative millisecond" in problem
    out = t.step(["SYN"])
    assert acts(out) == ["SELL" if held else "DATA_ERROR"], out
    assert repr(cursor(t)) == repr(BAD_CURSOR[name])


# ------------------------------------------------------------------ time columns
def na_at(d, col, i, dtype=None):
    d = d.copy()
    if dtype:
        d[col] = d[col].astype(dtype)
    d[col] = d[col].where(d.index != i)
    return d


def put(d, i, value):
    d = d.copy()
    values = d["created_at"].tolist()
    values[i] = value
    column = np.empty(len(values), dtype=object)
    for k, v in enumerate(values):
        column[k] = v
    d["created_at"] = column
    return d


RAISED = {   # raised inside the R1 validator
    "nullable_missing_last": (lambda d: na_at(d, "created_at", 399, "Int64"), "row 399: created_at has no value"),
    "nullable_missing_first": (lambda d: na_at(d, "created_at", 0, "Int64"), "row 0: created_at has no value"),
    "duplicate_created_at": (lambda d: pd.concat([d, d[["created_at"]]], axis=1), ": created_at is duplicated or nested (2 columns)"),
    "triple_created_at": (lambda d: pd.concat([d, d[["created_at"]], d[["created_at"]]], axis=1), "(3 columns)"),
    "duplicate_timestamp": (lambda d: pd.concat([d, d[["timestamp"]]], axis=1), ": timestamp is duplicated or nested (2 columns)"),
}
REFUSED = {
    "float_missing": (lambda d: na_at(d, "created_at", 7), "row 7: created_at has no value"),
    "object_none": (lambda d: put(d, 5, None), "row 5: created_at has no value"),
    "object_na": (lambda d: put(d, 6, pd.NA), "row 6: created_at has no value"),
    "object_nat": (lambda d: put(d, 6, pd.NaT), "row 6: created_at has no value"),
    "fraction": (lambda d: put(d, 3, 1795240800000.5), "row 3: created_at 1795240800000.5 is not whole milliseconds"),
    "infinite": (lambda d: d.assign(created_at=d["created_at"].where(d.index != 4, np.inf)), "row 4: created_at inf is not whole milliseconds"),
    "text_row": (lambda d: put(d, 9, "yesterday"), "row 9: created_at 'yesterday' is not whole milliseconds (object)"),
    "bool_row": (lambda d: put(d, 9, True), "row 9: created_at True is not whole milliseconds"),
    "tuple_row": (lambda d: put(d, 9, (1, 2)), "row 9: created_at (1, 2) is not whole milliseconds"),
    "whole_floats": (lambda d: d.assign(created_at=d["created_at"].astype(float)), "not whole milliseconds stored as integers (float64)"),
    "object_ints": (lambda d: d.assign(created_at=d["created_at"].astype(object)), "not whole milliseconds stored as integers (object)"),
    "datetimes": (lambda d: d.assign(created_at=d["timestamp"]), "row 0: created_at Timestamp("),
    "category": (lambda d: d.assign(created_at=d["created_at"].astype("category")), "not whole milliseconds"),
    "missing_column": (lambda d: d.drop(columns=["created_at"]), "created_at is missing, so completion cannot be checked"),
    "timestamp_nat": (lambda d: na_at(d, "timestamp", 11), "row 11: timestamp has no value"),
    "timestamp_text": (lambda d: d.assign(timestamp=d["timestamp"].astype(str)), "timestamp column is not UTC time"),
    "timestamp_object_none": (lambda d: d.assign(timestamp=d["timestamp"].astype(object).where(d.index != 2, None)),
                              "row 2: timestamp has no value"),
}
ALL = dict(RAISED, **REFUSED)


def check_time_refusal(tmp_path, name, case):
    change, words = ALL[name]
    move = {"stop": 0.9, "take": 1.6, "hold": 1.0, "unpriced": None, "flat": 1.0}[case]
    f = Feed(400, 1.0)
    px = f.m.close()
    f.px = None if move is None else px * move
    frames, rejected = [], []

    def data(*a):
        d = change(f.m.klines(*a))
        frames.append((d, d.copy()))
        return d
    t = f.trader(tmp_path, data_fn=data, on_rejected=rejected.append)
    if case != "flat":
        hold(t, px)
    prev = f.open_ms(399)
    set_cursor(t, prev)
    problem = t._candle_problem(change(f.m.klines("SYN", "5m", 400)), "SYN")
    assert "candles for SYN 5m (source: " in problem and words in problem, problem
    out = t.step(["SYN"])
    assert cursor(t) == prev and rejected == []
    if case == "flat":
        assert acts(out) == ["DATA_ERROR"] and words in out[0]["reason"] and t.ledger["positions"] == {}
        assert t.ledger["last_prices"] == {} and t.ledger["price_info"] == {}
    elif case == "unpriced":
        assert acts(out) == ["DATA_ERROR", "UNPRICED"] and words in t.ledger["unpriced"]["SYN"]["reason"], out
        assert t.ledger["trades"] == [] and t.ledger["pending_exits"] == {} and t.ledger["last_prices"]["SYN"] == px
    elif case == "hold":
        assert acts(out) == ["HOLD"] and words in out[0]["reason"] and t.ledger["unpriced"] == {}, out
        assert t.ledger["price_info"]["SYN"]["source"] == "quote"
    else:
        reason = {"stop": "stop_loss", "take": "take_profit"}[case]
        assert acts(out) == ["SELL"] and out[0]["reason"] == reason, out
        slip = t.settings.stop_slippage_pct if case == "stop" else t.settings.slippage_pct
        assert t.ledger["trades"][0]["exit_price"] == pytest.approx(px * move * (1 - slip), rel=1e-9) and t.reconcile() == []
    for given, copy in frames:            # no row dropped, filled or converted
        pd.testing.assert_frame_equal(given, copy)
    assert frames


@pytest.mark.parametrize("case", ["stop", "take", "hold", "unpriced", "flat"])
@pytest.mark.parametrize("name", sorted(RAISED))
def test_defect_time_column_that_raised_in_the_validator(tmp_path, name, case):
    check_time_refusal(tmp_path, name, case)


@pytest.mark.parametrize("case", ["stop", "unpriced", "flat"])
@pytest.mark.parametrize("name", sorted(REFUSED))
def test_message_time_column_already_refused(tmp_path, name, case):
    check_time_refusal(tmp_path, name, case)


def test_defect_unusable_time_without_a_price_still_blocks_entries_elsewhere(tmp_path):
    f, good = Feed(ENTRY_BAR, None), Market(i=ENTRY_BAR)

    def data(p, i, n):
        return na_at(f.m.klines(p, i, n), "created_at", 5, "Int64") if p == "SYN" else good.klines(p, i, n)
    t = f.trader(tmp_path, data_fn=data, quote_fn=None)
    hold(t, f.m.close())
    out = t.step(["SYN", "OTHER"])
    assert acts(out) == ["DATA_ERROR", "UNPRICED"] and acts(out, "OTHER") == ["BLOCKED"] and list(t.ledger["positions"]) == ["SYN"]


@pytest.mark.parametrize("dtype", ["int64", "Int64", "uint64"])
@pytest.mark.parametrize("with_timestamp", [True, False])
def test_control_valid_whole_millisecond_times_still_trade(tmp_path, dtype, with_timestamp):
    m = Market()

    def data(*a):
        d = m.klines(*a)
        d["created_at"] = d["created_at"].astype(dtype)
        return d if with_timestamp else d.drop(columns=["timestamp"])
    t = make(tmp_path, m, data_fn=data)
    out = t.step(["SYN"])
    assert acts(out) == ["BUY"], out
    assert t.ledger["last_bar"]["SYN"] == int(m.df["created_at"].iloc[m.i]) and type(t.ledger["last_bar"]["SYN"]) is int
    assert "BUY" not in acts(t.step(["SYN"]))


def test_control_unrelated_computation_errors_stay_fail_closed(tmp_path, monkeypatch):
    f = Feed(400, 1.0)
    px = f.m.close()
    f.px = px * 0.9
    t = f.trader(tmp_path)
    hold(t, px)

    def boom(*a, **k):
        raise TypeError("indicator bug")
    monkeypatch.setattr(PT, "generate_signals", boom)
    out = t.step(["SYN"])
    assert acts(out) == ["ERROR", "UNPRICED"] and "indicator bug" in out[0]["reason"] and "SYN" in t.ledger["positions"]
