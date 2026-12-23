"""Test groups and the parallel runner (tests/run_groups.py): offline, synthetic test folders only."""
import json
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_groups as RG  # noqa: E402


def test_every_test_file_is_in_full_and_the_groups_name_only_real_files():
    groups, files = RG.load_groups(), RG.discover()
    assert "test_run_groups.py" in files and RG.select("full", groups, files) == files
    fast = RG.select("fast", groups, files)
    assert fast and set(fast) < set(files)
    assert all(groups["files"][f] < groups["fast_limit_s"] for f in fast)
    named = {f for members in groups["integration"].values() for f in members}
    assert named <= set(files) | set(groups["files"]), sorted(named - set(files))
    for name in groups["integration"]:
        assert set(RG.select(f"integration:{name}", groups, files)) <= set(files)
    with pytest.raises(SystemExit):
        RG.select("integration:nonexistent", groups, files)


def test_the_schedule_places_every_file_exactly_once_longest_first():
    secs = {"a": 100.0, "b": 90.0, "c": 50.0, "d": 40.0, "e": 10.0}
    files = sorted(secs) + ["new_unmeasured"]
    plan = RG.schedule(files, secs, 3)
    flat = [f for chunk in plan for f in chunk]
    assert sorted(flat) == sorted(files) and len(flat) == len(set(flat))
    loads = sorted(sum(secs.get(f, 50.0) for f in c) for c in plan)
    assert loads == [100.0, 110.0, 130.0]
    assert RG.schedule(files, secs, 3) == plan                      # deterministic
    assert RG.schedule(files, secs, 1) == [sorted(files)]
    assert len(RG.schedule(["a"], secs, 4)) == 1                     # no empty workers


def test_only_a_file_longer_than_an_even_share_is_split():
    secs = {"big.py": 300.0, "a.py": 60.0, "b.py": 40.0}
    units, s = RG.shard_units(sorted(secs), secs, 4)                # even share 100 s: big.py into 3 shards
    assert units == ["a.py", "b.py", "big.py#0/3", "big.py#1/3", "big.py#2/3"] and s["big.py#1/3"] == 100.0
    assert RG.shard_units(sorted(secs), secs, 1) == (sorted(secs), secs)
    assert RG.shard_units(["a.py", "b.py"], {"a.py": 50.0, "b.py": 50.0}, 2)[0] == ["a.py", "b.py"]
    assert RG.worker_args(["a.py", "big.py#0/3", "big.py#2/3"]) == (["a.py", "big.py"],
                                                                     {"big.py": {"k": 3, "keep": [0, 2]}})


class _Item:
    def __init__(self, path):
        self.path = path


def test_the_shard_filter_keeps_positions_modulo_k_and_is_inert_without_its_setting(monkeypatch):
    items = [_Item(os.path.join("x", "test_big.py")) for _ in range(5)] + [_Item(os.path.join("x", "test_other.py"))]
    dropped = []
    config = types.SimpleNamespace(hook=types.SimpleNamespace(pytest_deselected=lambda items: dropped.extend(items)))
    monkeypatch.delenv(RG.SHARD_ENV, raising=False)
    kept = list(items)
    RG.pytest_collection_modifyitems(None, config, kept)
    assert kept == items and not dropped
    monkeypatch.setenv(RG.SHARD_ENV, json.dumps({"test_big.py": {"k": 2, "keep": [1]}}))
    kept = list(items)
    RG.pytest_collection_modifyitems(None, config, kept)
    assert kept == [items[1], items[3], items[5]] and dropped == [items[0], items[2], items[4]]


JUNIT = """<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest">
<testcase classname="tests.test_x" name="test_a" time="1.5"/>
<testcase classname="tests.test_x" name="test_b" time="0.1"><skipped message="needs symlinks"/></testcase>
<testcase classname="tests.test_y" name="test_c[1]" time="2.0"><failure message="assert 1 == 2"/></testcase>
<testcase classname="tests.test_y" name="test_d" time="0.2"><error message="fixture broke"/></testcase>
</testsuite></testsuites>"""


def test_reports_are_counted_and_compared_test_by_test(tmp_path):
    p = tmp_path / "a.xml"
    p.write_text(JUNIT, encoding="utf-8")
    r = RG.read_junit(str(p))
    s = RG.summarise(r)
    assert (s["tests"], s["passed"], s["skipped"], s["failed"], s["error"]) == (4, 1, 1, 1, 1)
    assert s["skips"] == ["tests.test_x::test_b (needs symlinks)"]
    assert s["failures"] == ["tests.test_y::test_c[1]", "tests.test_y::test_d"]
    assert RG.compare(r, r)["same"]
    q = tmp_path / "b.xml"
    q.write_text(JUNIT.replace('<failure message="assert 1 == 2"/>', "").replace(
        '<testcase classname="tests.test_x" name="test_a" time="1.5"/>', ""), encoding="utf-8")
    c = RG.compare(r, RG.read_junit(str(q)))
    assert not c["same"] and c["only_in_first"] == ["tests.test_x::test_a"]
    assert c["outcome_changed"] == [("tests.test_y::test_c[1]", "failed", "passed")]


def test_a_missing_or_non_empty_guard_log_is_a_failure(tmp_path):
    clean, dirty, missing = tmp_path / "c.jsonl", tmp_path / "d.jsonl", tmp_path / "m.jsonl"
    clean.write_text("", encoding="utf-8")
    dirty.write_text('{"kind": "connect"}\n', encoding="utf-8")
    assert RG.guard_state([str(clean)]) == (True, [])
    ok, problems = RG.guard_state([str(clean), str(dirty), str(missing)])
    assert not ok and len(problems) == 2 and "did not load" in problems[1] and "attempted" in problems[0]


def test_a_parallel_run_executes_each_test_once_and_reports_exact_counts(tmp_path):
    t = tmp_path / "suite"
    t.mkdir()
    (t / "test_one.py").write_text("def test_a():\n    assert True\n\ndef test_b():\n    assert True\n",
                                   encoding="utf-8")
    (t / "test_two.py").write_text("import pytest\n\ndef test_c():\n    assert True\n\n"
                                   "@pytest.mark.skip(reason='kept skip')\ndef test_d():\n    pass\n",
                                   encoding="utf-8")
    (t / "test_three.py").write_text("def test_e():\n    assert 1 == 2\n", encoding="utf-8")
    out = tmp_path / "out"
    doc = RG.run(["test_one.py", "test_two.py", "test_three.py"], 2, str(out), tests_dir=str(t),
                 seconds={"test_one.py": 5, "test_two.py": 3, "test_three.py": 1}, cwd=str(t), split=False)
    assert doc["workers"] == 2 and doc["tests"] == 5 and doc["split"] == []
    assert (doc["passed"], doc["failed"], doc["skipped"]) == (3, 1, 1) and doc["ok"] is False
    assert doc["skips"][0].endswith("(kept skip)") and doc["failures"] == ["test_three::test_e"]
    assert json.load(open(out / "summary.json", encoding="utf-8"))["tests"] == 5
    with pytest.raises(SystemExit):
        RG.run(["test_one.py"], 9, str(out), tests_dir=str(t), cwd=str(t))


def test_a_split_file_runs_every_test_exactly_once_across_workers(tmp_path):
    t = tmp_path / "suite"
    t.mkdir()
    (t / "test_big.py").write_text("import pytest\n\n@pytest.mark.parametrize('n', range(5))\n"
                                   "def test_p(n):\n    assert n != 3\n", encoding="utf-8")
    (t / "test_small.py").write_text("def test_s():\n    assert True\n", encoding="utf-8")
    out = tmp_path / "out"
    doc = RG.run(["test_big.py", "test_small.py"], 2, str(out), tests_dir=str(t),
                 seconds={"test_big.py": 100, "test_small.py": 1})
    assert doc["split"] == ["test_big.py"] and doc["workers"] == 2 and doc["ran_more_than_once"] == []
    assert (doc["tests"], doc["passed"], doc["failed"]) == (6, 5, 1) and len(doc["failures"]) == 1
    assert doc["failures"][0].endswith("test_big::test_p[3]")      # the module prefix depends on the rootdir
    w1, w2 = (sorted(n.rsplit(".", 1)[-1] for n in RG.read_junit(str(out / f"worker{i}.xml"))) for i in (1, 2))
    assert w1 == ["test_big::test_p[0]", "test_big::test_p[2]", "test_big::test_p[4]", "test_small::test_s"]
    assert w2 == ["test_big::test_p[1]", "test_big::test_p[3]"]


def test_cap_threads_splits_cores_between_workers(monkeypatch):
    monkeypatch.setattr(RG.os, "cpu_count", lambda: 16)
    env = RG.cap_threads({}, 4)
    assert all(env[name] == "2" for name in RG.THREAD_VARS)


def test_cap_threads_keeps_caller_value_and_never_goes_below_one(monkeypatch):
    monkeypatch.setattr(RG.os, "cpu_count", lambda: None)
    env = RG.cap_threads({"OMP_NUM_THREADS": "8"}, 4)
    assert env["OMP_NUM_THREADS"] == "8"
    assert env["MKL_NUM_THREADS"] == "1"
