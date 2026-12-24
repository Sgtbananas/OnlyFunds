"""suite_queue: one suite at a time, in a sensible order, and nothing left blocked by a dead suite."""
import os
import subprocess
import sys
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import suite_queue as SQ  # noqa: E402

pytestmark = pytest.mark.skipif(os.name != "nt", reason="the queue uses Windows file locks")

SUITE = """
import sys, time
sys.path.insert(0, sys.argv[1])
import suite_queue
from suite_queue import Turn
label, expected, hold, log = sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
real, ago = time.time_ns, int(sys.argv[6])
suite_queue.time.time_ns = lambda: real() - ago * 10**9
with Turn(label, expected, say=lambda t: print(t, flush=True), poll_s=0.05):
    with open(log, "a") as f: f.write(label + " start\\n")
    time.sleep(hold)
    with open(log, "a") as f: f.write(label + " end\\n")
"""


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setenv(SQ.DIR_ENV, str(tmp_path / "queue"))
    monkeypatch.delenv(SQ.HELD_ENV, raising=False)            # this test may itself run inside a queued suite
    return tmp_path


def start(queue, label, expected=0.0, hold=0.2, ago=0):
    env = {k: v for k, v in os.environ.items() if k != SQ.HELD_ENV}
    return subprocess.Popen([sys.executable, "-c", SUITE, HERE, label, str(expected), str(hold), str(queue / "log"), str(ago)],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def wait_for_tickets(queue, count):
    deadline = time.monotonic() + 30
    while len(list((queue / "queue").glob("*.ticket"))) < count:
        assert time.monotonic() < deadline, "suites did not queue in time"
        time.sleep(0.05)


def lines(queue):
    return (queue / "log").read_text().splitlines()


def test_suites_started_together_never_overlap(queue):
    procs = [start(queue, f"s{i}") for i in range(5)]
    for p in procs:
        out = p.communicate(timeout=60)[0]
        assert p.returncode == 0, out
    seen = lines(queue)
    assert len(seen) == 10
    for a, b in zip(seen[::2], seen[1::2]):
        assert a.split()[0] == b.split()[0] and (a.split()[1], b.split()[1]) == ("start", "end")
    assert not list((queue / "queue").glob("*.ticket"))


def test_a_quick_suite_goes_before_a_long_one_that_is_waiting(queue):
    with SQ.Turn("running", 4000):
        long = start(queue, "long", 4000)
        wait_for_tickets(queue, 2)
        quick = start(queue, "quick", 60)
        wait_for_tickets(queue, 3)
        assert not (queue / "log").exists()                   # a running suite is never interrupted
    for p in (long, quick):
        assert p.wait(timeout=60) == 0
    assert lines(queue) == ["quick start", "quick end", "long start", "long end"]


def test_a_long_suite_is_not_held_back_for_ever(queue):
    with SQ.Turn("running"):
        long = start(queue, "long", 4000, ago=5000)           # has waited longer than its own length
        wait_for_tickets(queue, 2)
        quick = start(queue, "quick", 60)
        wait_for_tickets(queue, 3)
    for p in (long, quick):
        assert p.wait(timeout=60) == 0
    assert lines(queue) == ["long start", "long end", "quick start", "quick end"]


def test_a_killed_suite_does_not_block_the_next(queue):
    dead = start(queue, "dead", hold=60)
    deadline = time.monotonic() + 30
    while not (queue / "log").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    dead.kill()
    dead.wait(timeout=30)
    said = []
    with SQ.Turn("next", say=said.append, poll_s=0.05):
        pass
    assert any("left behind by a suite that has ended" in s for s in said)


def test_a_suite_inside_a_suite_does_not_wait_for_its_parent(queue):
    with SQ.Turn("outer"):
        with SQ.Turn("inner") as inner:
            assert inner.ticket is None
        assert os.environ[SQ.HELD_ENV]                        # the inner one did not end the outer turn
    assert SQ.HELD_ENV not in os.environ


def test_the_turn_is_given_back_after_an_error(queue):
    with pytest.raises(ValueError):
        with SQ.Turn("broken"):
            raise ValueError("boom")
    with SQ.Turn("next", on_wait=lambda: False):              # would raise QueueAborted if it had to wait
        pass


def test_an_unreadable_ticket_is_reported_not_hidden(queue):
    folder = queue / "queue"
    folder.mkdir()
    said = []
    with open(folder / "0-1.ticket", "w") as f:
        f.write("{broken")
        f.flush()
        with pytest.raises(SQ.QueueAborted):
            SQ.Turn("me", say=said.append, poll_s=0.01, on_wait=lambda: not said).__enter__()
    assert len(said) == 1 and "0-1.ticket (details not readable: JSONDecodeError)" in said[0]


def test_the_real_queue_does_not_depend_on_the_environment(monkeypatch):
    monkeypatch.delenv(SQ.DIR_ENV, raising=False)
    real = SQ.queue_dir()
    monkeypatch.setenv("USERPROFILE", r"C:\somewhere\else")
    monkeypatch.setenv("HOME", r"C:\somewhere\else")
    assert SQ.queue_dir() == real
