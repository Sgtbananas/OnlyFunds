"""One OnlyFunds test suite at a time on this machine; the others wait for their turn.

Several full suites at once pinned the CPU at 100% and made every one of them slower. Each runner
(tests/run_groups.py and the control centre's resumable_tests.py) now takes a turn here before it starts.
Standard library only. An identical copy lives beside resumable_tests.py; keep the two the same.

- An operating-system lock on ``running.lock`` decides who runs. Windows drops it when a process ends for
  any reason, so a crashed or killed suite can never block the others.
- Order: arrival time plus the suite's expected length. A quick suite passes a long one that is still
  waiting, but only for a limited time, so a long suite is never held back for ever. A running suite is never interrupted.
- Each suite keeps its ticket file open. Windows refuses to delete an open file, so a ticket that can be
  deleted was left by a dead suite; it is cleared and reported.
- A runner started inside a running suite (a test of the runner) sees HELD_ENV and does not queue, so it
  cannot wait for its own parent.
"""
from __future__ import annotations

import errno
import json
import os
import time
from pathlib import Path
from typing import Callable, List, Optional

HELD_ENV = "OF2_SUITE_QUEUE_HELD"
DIR_ENV = "OF2_SUITE_QUEUE_DIR"          # tests only: a private queue
REPORT_EVERY_S = 60.0


def queue_dir() -> Path:
    """The same folder for every runner. Windows is asked for the home folder because the dashboard gives its
    test runs a private USERPROFILE, which would otherwise give them a private queue."""
    if os.environ.get(DIR_ENV):
        return Path(os.environ[DIR_ENV])
    if os.name != "nt":
        return Path.home() / ".onlyfunds" / "test-queue"
    import ctypes
    buffer = ctypes.create_unicode_buffer(260)
    code = ctypes.windll.shell32.SHGetFolderPathW(None, 0x28, None, 0, buffer)      # CSIDL_PROFILE
    if code != 0 or not buffer.value:
        raise OSError(f"suite_queue.queue_dir: Windows did not give the home folder (code {code})")
    return Path(buffer.value) / ".onlyfunds" / "test-queue"


class QueueAborted(RuntimeError):
    """The suite gave up before its turn came (on_wait returned False)."""


class Turn:
    """``with Turn(label, expected_s):`` waits for this suite's turn and holds it until the block ends."""

    def __init__(self, label: str, expected_s: float = 0.0, say: Callable[[str], None] = print,
                 poll_s: float = 3.0, on_wait: Optional[Callable[[], Optional[bool]]] = None):
        self.label, self.expected_s, self.say = label, max(0.0, float(expected_s)), say
        self.poll_s, self.on_wait = poll_s, on_wait
        self.ticket: Optional[Path] = None
        self._ticket_file = self._lock_file = None

    def __enter__(self) -> "Turn":
        if os.environ.get(HELD_ENV):
            return self
        if os.name != "nt":
            self.say("suite_queue: this queue needs Windows file locks; running WITHOUT waiting for other suites")
            return self
        folder = queue_dir()
        folder.mkdir(parents=True, exist_ok=True)
        rank = time.time_ns() + int(self.expected_s * 1e9)
        self.ticket = folder / f"{rank:020d}-{os.getpid()}.ticket"
        self._ticket_file = open(self.ticket, "x", encoding="utf-8")
        try:
            self._write_ticket("waiting")
            self._lock_file = open(folder / "running.lock", "a+b")
            self._wait()
            self._write_ticket("running")
        except BaseException:
            self._release()
            raise
        os.environ[HELD_ENV] = self.ticket.name              # inherited by this suite's workers
        return self

    def __exit__(self, *exc) -> None:
        self._release()

    def _write_ticket(self, state: str) -> None:
        self._ticket_file.seek(0)
        self._ticket_file.truncate()
        self._ticket_file.write(json.dumps({"label": self.label, "pid": os.getpid(), "state": state,
                                            "since": time.strftime("%H:%M:%S")}))
        self._ticket_file.flush()

    def _wait(self) -> None:
        started, reported = time.monotonic(), None
        while True:
            others = self._others()
            if not any(p.name < self.ticket.name for p in others) and self._try_lock():
                break
            if self.on_wait is not None and self.on_wait() is False:
                raise QueueAborted(f"suite_queue: {self.label!r} stopped waiting for its turn")
            now = time.monotonic()
            if reported is None or now - reported >= REPORT_EVERY_S:
                reported = now
                self.say(f"suite_queue: {self.label!r} is waiting for its turn. Other suites: "
                         + ("; ".join(self._describe(p) for p in others) or "one is just finishing"))
            time.sleep(self.poll_s)
        if reported is not None:
            self.say(f"suite_queue: {self.label!r} starts after waiting {(time.monotonic() - started) / 60:.1f} min")

    def _try_lock(self) -> bool:
        import msvcrt
        self._lock_file.seek(0)
        try:
            msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EDEADLK, getattr(errno, "EDEADLOCK", errno.EDEADLK)):
                return False                                 # another suite is running
            raise OSError(exc.errno, f"suite_queue: cannot lock {self._lock_file.name}: {exc}") from exc

    def _others(self) -> List[Path]:
        live = []
        for path in sorted(self.ticket.parent.glob("*.ticket")):
            if path.name == self.ticket.name:
                continue
            try:
                path.unlink()
                self.say(f"suite_queue: cleared {path.name}, left behind by a suite that has ended")
            except FileNotFoundError:
                pass                                         # that suite ended just now
            except PermissionError:
                live.append(path)
        return live

    @staticmethod
    def _describe(path: Path) -> str:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return f"{data['label']} ({data['state']} since {data['since']}, pid {data['pid']})"
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return f"{path.name} (details not readable: {type(exc).__name__})"

    def _release(self) -> None:
        if self.ticket is not None and os.environ.get(HELD_ENV) == self.ticket.name:
            del os.environ[HELD_ENV]
        if self._ticket_file is not None:
            self._ticket_file.close()
            for attempt in range(20):
                try:
                    self.ticket.unlink()
                    break
                except FileNotFoundError:
                    break                                    # another suite cleared it after the close
                except PermissionError as exc:               # another suite is reading it at this moment
                    if attempt == 19:
                        self.say(f"suite_queue: own ticket {self.ticket.name} not removed ({exc}); the next suite clears it")
                    time.sleep(0.05)
        if self._lock_file is not None:
            self._lock_file.close()                          # Windows releases the lock with the file
        self.ticket = self._ticket_file = self._lock_file = None
