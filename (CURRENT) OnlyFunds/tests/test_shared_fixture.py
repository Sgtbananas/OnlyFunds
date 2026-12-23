"""tests/shared_fixture.py: one build per run, a private build without a runner, and no use of failed or partial data."""
import os
import subprocess
import sys

import pytest

from tests import run_groups as RG
from tests.shared_fixture import SHARED_ENV, shared

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINDOWS = pytest.mark.skipif(os.name != "nt", reason="sharing needs Windows file locks")
CHILD = """
import os, sys, time
from tests.shared_fixture import shared
def build(root):
    open(os.path.join(sys.argv[1], "built"), "a").write("x")
    print("building", flush=True)
    time.sleep(float(sys.argv[2]))
    (root / "data").write_text("ok")
    return {"root": root}
print((shared("w", build, None, poll_s=0.05)["root"] / "data").read_text())
"""


def child(tmp_path, seconds):
    return subprocess.Popen([sys.executable, "-B", "-c", CHILD, str(tmp_path), str(seconds)], cwd=APP, text=True,
                            env={**os.environ, SHARED_ENV: str(tmp_path / "shared")}, stdout=subprocess.PIPE)


@WINDOWS
def test_processes_at_the_same_time_build_once_and_all_get_the_data(tmp_path):
    kids = [child(tmp_path, 1) for _ in range(3)]
    assert [k.communicate(timeout=60)[0].split()[-1] for k in kids] == ["ok"] * 3
    assert (tmp_path / "built").read_text() == "x"


@WINDOWS
def test_a_killed_builder_does_not_block_the_next_one(tmp_path):
    first = child(tmp_path, 60)
    assert first.stdout.readline().strip() == "building"
    first.kill()
    first.communicate(timeout=30)
    assert child(tmp_path, 0).communicate(timeout=60)[0].split() == ["building", "ok"]
    assert (tmp_path / "built").read_text() == "xx"


@WINDOWS
def test_a_failed_build_raises_and_leaves_nothing_to_reuse(tmp_path, monkeypatch):
    monkeypatch.setenv(SHARED_ENV, str(tmp_path / "shared"))

    def broken(root):
        raise ValueError("no world")
    with pytest.raises(ValueError, match="no world"):
        shared("w", broken, None)
    assert shared("w", lambda root: 5, None) == 5
    assert shared("w", broken, None) == 5                    # built: not built again


@WINDOWS
def test_waiting_for_ever_is_an_error(tmp_path, monkeypatch):
    slow = child(tmp_path, 60)
    try:
        assert slow.stdout.readline().strip() == "building"
        monkeypatch.setenv(SHARED_ENV, str(tmp_path / "shared"))
        with pytest.raises(TimeoutError, match="w: not built within"):
            shared("w", lambda root: 1, None, limit_s=0.2, poll_s=0.05)
    finally:
        slow.kill()
        slow.communicate(timeout=30)


def test_without_a_runner_every_process_builds_its_own(tmp_path_factory, monkeypatch):
    monkeypatch.delenv(SHARED_ENV, raising=False)
    a, b = (shared("w", lambda root: root, tmp_path_factory) for _ in range(2))
    assert a != b and a.is_dir() and b.is_dir()


def test_the_groups_file_names_real_files_for_every_shared_setup():
    for name, files in RG.load_groups()["shared_setup"].items():
        assert files and set(files) <= set(RG.discover()), name


def test_fsync_in_tests_still_refuses_a_closed_file(tmp_path):
    f = open(tmp_path / "x", "w")
    fd = f.fileno()
    os.fsync(fd)
    os.fsync(f)
    f.close()
    with pytest.raises((OSError, ValueError)):
        os.fsync(f)
