"""Helpers for the exchange-clock tests (no tests here): the helper part of OF2_CLOCK_SAFETY_R2_2026-12-01/tests/test_clock_provenance.py, unchanged.
Real client code; only the session and the clocks are fake."""
import copy
import json
import logging
import math
import os
import sys
from datetime import datetime, timezone

import pytest
import requests

from core import forward_reports as FR
from core import live_data as L
from core import monitoring as M
from core import session as S
from core.forward import ForwardPaperEngine
from core.selection import StrategySelector
from tests.test_forward import settings
from tests.test_gap_recovery import frame, raw

H = 3_600_000
T0 = 490_000 * H + 600_000             # a real-looking time, ten minutes into an hour
SECRET = "apiKey=SECRET123"


class Clocks:
    """Injected local and monotonic clocks. ``step`` moves only the local clock, as a correction of the computer clock does."""

    def __init__(self, wall=T0, mono=10_000.0):
        self.wall, self.mono = wall, mono

    def monotonic(self):
        return self.mono

    def __getattr__(self, name):
        return getattr(__import__("time"), name)

    def advance(self, seconds):
        self.wall += int(seconds * 1000)
        self.mono += seconds

    def step(self, ms):
        self.wall += ms


class Session:
    """Guarded fake exchange: each /time call takes the next answer (the last one repeats)."""

    def __init__(self, clocks, answers, rows=()):
        self.clocks, self.answers, self.rows, self.calls = clocks, list(answers), list(rows), []
        self.delay = 0.0

    def get(self, url, params=None, timeout=None):
        assert url.startswith(L.REST_BASE), url
        path = url[len(L.REST_BASE):]
        self.calls.append(path)
        if path == "/api/v3/time":
            self.clocks.advance(self.delay)
            a = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
            if isinstance(a, BaseException):
                raise a
            if callable(a):
                a = a()
            status, body = a if isinstance(a, tuple) else (200, a)
        elif path == "/api/v3/klines":
            status, body = 200, self.rows
        elif path == "/api/v3/ticker/bookTicker":
            status, body = 200, {"bidPrice": "100", "askPrice": "100.1", "bidQty": "5", "askQty": "5"}
        elif path == "/api/v3/depth":
            status, body = 200, {"bids": [["100", "5"]], "asks": [["100.1", "5"]], "lastUpdateId": 1}
        else:
            assert path == "/api/v3/ticker/24hr", path
            status, body = 200, {"lastPrice": "100", "volume": "1", "quoteVolume": "1", "priceChangePercent": "0", "count": 1}
        r = requests.Response()
        r.status_code = status
        r._content = (body if isinstance(body, str) else json.dumps(body)).encode("utf-8")
        return r

    def times(self):
        return self.calls.count("/api/v3/time")


@pytest.fixture
def make(monkeypatch):
    def build(answers, rows=(), wall=T0, mono=10_000.0):
        clk = Clocks(wall, mono)
        monkeypatch.setattr(L, "time", clk)
        monkeypatch.setattr(L, "utc_now_ms", lambda: clk.wall)
        cl = L.BinancePublicClient(session=Session(clk, answers, rows), sleep=lambda s: None, min_interval=0)
        return cl, clk
    return build


def exchange(clk_holder, offset):
    """A server whose clock is ``offset`` ms ahead of the (correct) local clock at the moment of the answer."""
    return lambda: {"serverTime": clk_holder[0].wall + offset}


def server(make, offset=0, first=(), rows=(), **kw):
    holder = []
    cl, clk = make(list(first) + [exchange(holder, offset)], rows, **kw)
    holder.append(clk)
    return cl, clk


DOWN = requests.ConnectionError("no route " + SECRET)


def warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.name.endswith("live_data") and "now_ms" in r.getMessage()]


def rows_to(last_open, n=70):
    return [raw(last_open // H - n + 1 + i) for i in range(n)]
