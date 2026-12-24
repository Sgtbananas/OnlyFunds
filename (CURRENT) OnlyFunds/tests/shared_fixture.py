"""Expensive, read-only test data built once per suite run and shared by its pytest processes.

The runners split a long test file over several processes, and each one used to build the same data again (5 to 7
minutes each time, ten times per run, measured 23 Dec 2026). A runner names one fresh folder per run in
``OF2_SHARED_FIXTURES``; without it (plain pytest) every process builds its own copy, as before.

- The first process to take the operating-system lock builds; the others wait. Windows drops the lock when a process
  ends for any reason, so a killed builder never blocks the rest: the next one builds in a new folder.
- ``<name>.ready`` is written last, so half-built data is never used.
- Users must only copy the data, never change it, and check that at teardown (see ``world`` in test_paper_access).
"""
import os
import pickle
import tempfile
import time
import warnings
from pathlib import Path

SHARED_ENV = "OF2_SHARED_FIXTURES"
WAIT_LIMIT_S = 3600.0


def _lock(file):
    import msvcrt
    file.seek(0)
    try:
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        return True
    except OSError:
        return False


def shared(name, build, tmp_path_factory, limit_s=WAIT_LIMIT_S, poll_s=0.5):
    """``build(folder)``'s picklable result, built once per run. A failed build raises here and is tried again by the
    next process, so every process that needs the data reports the failure itself."""
    root = os.environ.get(SHARED_ENV)
    if root and os.name != "nt":
        warnings.warn(f"shared_fixture.shared: {name}: sharing needs Windows file locks; building a private copy")
        root = None
    if not root:
        return build(tmp_path_factory.mktemp(name))
    folder = Path(root)
    folder.mkdir(parents=True, exist_ok=True)
    ready, started = folder / f"{name}.ready", time.monotonic()
    with open(folder / f"{name}.lock", "a+b") as lock:       # closing the file releases the lock
        while not ready.exists():
            if _lock(lock):
                if ready.exists():                           # finished between the two looks
                    break
                result = build(Path(tempfile.mkdtemp(prefix=f"{name}-", dir=folder)))
                part = folder / f"{name}.part"
                part.write_bytes(pickle.dumps(result))
                os.replace(part, ready)
                break
            if time.monotonic() - started > limit_s:
                raise TimeoutError(f"shared_fixture.shared: {name}: not built within {limit_s} s in {folder}")
            time.sleep(poll_s)
    return pickle.loads(ready.read_bytes())
