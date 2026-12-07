"""G2 bounded runner: copy-only, owns and always stops its own runtime, refuses an existing one, checks placement.

Nothing real is started: the machine (processes, listener, runtime HTTP, GPU, clock, the cycle itself) is a fake
``Host``. No Ollama, no GPU, no network.
"""
import ast
import json
import os
import sys
from datetime import datetime, timezone

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))
import assistant_runner as AR  # noqa: E402

GPU_IDLE = {"name": "NVIDIA GeForce RTX 3060 Ti", "total_mib": 8192, "used_mib": 780, "free_mib": 7412,
            "driver": "621.01"}
GOOD = {"where": "gpu", "gpu_fraction": 1.0, "size_bytes": 5, "size_vram_bytes": 5, "context_length": 24576}


class Proc:
    pid = 4242

    def __init__(self):
        self.running = True

    def poll(self):
        return None if self.running else 0


class FakeHost(AR.Host):
    """A machine with no runtime until the runner starts one. Knobs make single steps go wrong."""

    def __init__(self, **knobs):
        self.k = dict(existing=[], listener=False, ready=True, digest="d8b0f5e9760c" + "0" * 52, cycle_exit=0,
                      placements={t: dict(GOOD) for t in ("hypothesis", "review", "recommendation")},
                      lease_device="cuda", unloads=True, stop_works=True, vram_after=790, edit_source=None,
                      when=datetime(2026, 11, 14, 4, 0, tzinfo=timezone.utc), gpu=dict(GPU_IDLE), write_report=True)
        self.k.update(knobs)
        self.proc, self.events, self.loaded, self.t, self.cycle_argv = None, [], False, 0.0, None

    def now(self):
        return self.k["when"]

    def ollama_processes(self):
        own = [{"name": "ollama.exe", "pid": Proc.pid}] if self.proc is not None and self.proc.running else []
        return list(self.k["existing"]) + own

    def listening(self):
        return bool(self.k["listener"]) or (self.proc is not None and self.proc.running)

    def gpu(self):
        if self.k["gpu"] is None:
            return None
        used = self.k["vram_after"] if self.proc is not None and not self.proc.running else (
            5300 if self.loaded else self.k["gpu"]["used_mib"])
        return dict(self.k["gpu"], used_mib=used, free_mib=8192 - used)

    def get(self, path, timeout=5.0):
        if self.proc is None or not self.proc.running or not self.k["ready"]:
            raise ConnectionRefusedError(10061)
        if path == "/api/version":
            return {"version": "0.40.16"}
        if path == "/api/tags":
            return {"models": [{"name": AR.MODEL, "digest": self.k["digest"]}]}
        if path == "/api/ps":
            return {"models": [{"name": AR.MODEL}] if self.loaded else []}
        raise AssertionError(path)

    def start_server(self, exe, log_path):
        self.events.append("start")
        self.proc = Proc()
        return self.proc, None

    def stop_server(self, proc):
        assert proc is self.proc                       # only the process this runner started
        self.events.append("stop")
        if self.k["stop_works"]:
            proc.running = False
            self.loaded = False

    def run_cycle(self, argv, log_path, timeout):
        self.events.append("cycle")
        self.cycle_argv = argv
        root, out = argv[argv.index("--root") + 1], argv[argv.index("--out") + 1]
        if self.k["edit_source"]:
            with open(self.k["edit_source"], "ab") as f:
                f.write(b"x")
        if self.k["cycle_exit"] == 0 and self.k["write_report"]:
            with open(os.path.join(root, "registry.jsonl"), "ab") as f:      # the cycle writes to the COPY
                f.write(b'{"kind":"ai_proposal"}\n')
            os.makedirs(out)
            gen = {t: {"placement": p, "device": "cuda", "attempts": [{"device": "cuda", "raw_sha256": t[0] * 64}]}
                   for t, p in self.k["placements"].items()}
            rep = {"cycle_id": "abc123", "device": {"device": self.k["lease_device"], "reason": "test"},
                   "unload": {"ok": True}, "generation": gen,
                   "decisions": {t: [{"outcome": "accepted"}] for t in gen}}
            with open(os.path.join(out, "assistant_cycle_abc123.json"), "w", encoding="utf-8") as f:
                json.dump(rep, f)
        self.loaded = not self.k["unloads"]
        return self.k["cycle_exit"]

    def sleep(self, seconds):
        self.t += seconds

    def clock(self):
        return self.t


@pytest.fixture
def place(tmp_path):
    src = tmp_path / "registry"
    (src / "manifests").mkdir(parents=True)
    (src / "registry.jsonl").write_bytes(b'{"seq":1}\n{"seq":2}\n')
    (src / "manifests" / "XR-000001.json").write_bytes(b"{}\n")
    (src / "registry.lock").write_bytes(b"")
    exe = tmp_path / "ollama.exe"
    exe.write_bytes(b"")
    return {"source": str(src), "work": str(tmp_path / "run1"), "exe": str(exe), "tmp": tmp_path}


def go(place, host, work=None):
    return AR.run(place["source"], work or place["work"], place["exe"], host=host)


def snapshot(folder):
    return {os.path.relpath(os.path.join(d, n), folder): open(os.path.join(d, n), "rb").read()
            for d, _, names in os.walk(folder) for n in names}


# ---------------------------------------------------------------------------------------------- the good run
def test_a_bounded_run_works_on_a_copy_checks_placement_and_shuts_its_own_runtime_down(place):
    before = snapshot(place["source"])
    host = FakeHost()
    rec = go(place, host)
    assert rec["ok"] is True and rec["problems"] == [] and host.events == ["start", "cycle", "stop"]
    assert all(c["ok"] for c in rec["checks"].values()) and set(rec["checks"]) == {
        "copy_is_byte_identical", "runtime_ready", "model_digest", "nothing_loaded_before_the_cycle",
        "cycle_exit_code", "one_cycle_report", "lease_granted_cuda", "every_task_generated", "placement_gpu_in_full",
        "every_attempt_on_cuda", "model_unloaded", "no_ollama_process_left", "no_listener_left", "vram_back_at_idle",
        "source_unchanged"}
    assert snapshot(place["source"]) == before                      # the source is read, never written
    copy = os.path.join(place["work"], "registry_copy")
    assert open(os.path.join(copy, "registry.jsonl"), "rb").read().endswith(b'{"kind":"ai_proposal"}\n')
    argv = host.cycle_argv
    assert argv[argv.index("--root") + 1] == copy and "--no-cpu" in argv and argv[argv.index("--url") + 1] == AR.URL
    assert argv[argv.index("--gpu-lock") + 1] == os.path.join(place["work"], "gpu.lock")
    assert rec["cycle"]["placements"]["review"] == GOOD and rec["cycle"]["raw_sha256"]["review"] == ["r" * 64]
    assert rec["server_pid"] == Proc.pid and rec["gpu_before"]["used_mib"] == 780 and rec["gpu_after"]["used_mib"] == 790
    assert rec["checks"]["vram_back_at_idle"]["detail"] == {"before_mib": 780, "after_mib": 790, "tolerance_mib": 200}
    on_disk = json.load(open(os.path.join(place["work"], "runner_record.json"), encoding="utf-8"))
    assert on_disk["ok"] is True and on_disk["checks"] == rec["checks"]
    assert "not quality evidence" in rec["label"]
    assert AR.SERVER_ENV == {"OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_NO_CLOUD": "1", "OLLAMA_MAX_LOADED_MODELS": "1",
                             "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_NOPRUNE": "1"}
    assert (AR.MODEL, AR.DIGEST) == ("qwen3.5:4b", "d8b0f5e9760c")
    # a second run needs its own new folder and gets a fresh copy of the unchanged source
    with pytest.raises(AR.Refused, match="already exists"):
        go(place, FakeHost())
    again = go(place, FakeHost(), work=str(place["tmp"] / "run2"))
    assert again["ok"] and again["source_tree"] == rec["source_tree"]
    assert again["cycle"]["raw_sha256"] == rec["cycle"]["raw_sha256"]


# ---------------------------------------------------------------------------------------------- refusals
@pytest.mark.parametrize("knobs,text", [
    (dict(existing=[{"name": "ollama.exe", "pid": 77}]), "already exists"),
    (dict(existing=[{"name": "ollama app.exe", "pid": 78}]), "never stops or reuses"),
    (dict(listener=True), "already exists"),
    (dict(when=datetime(2026, 11, 14, 1, 0, tzinfo=timezone.utc)), "quiet window"),      # 12:00 Sydney
    (dict(gpu=None), "no NVIDIA GPU"),
])
def test_nothing_is_started_stopped_or_written_when_the_run_is_refused(place, knobs, text):
    host = FakeHost(**knobs)
    with pytest.raises(AR.Refused, match=text):
        go(place, host)
    assert host.events == [] and not os.path.exists(place["work"])   # no start, no stop, no folder, no copy


def test_the_work_folder_can_never_be_the_production_registry_or_the_source(place, monkeypatch):
    prod = place["tmp"] / "state" / "research_registry"
    prod.mkdir(parents=True)
    monkeypatch.setattr(AR, "PRODUCTION_REGISTRY", str(prod))
    spellings = [str(prod / "run"), str(prod / "a" / ".." / "run"), str(prod).upper() + os.sep + "run" + os.sep,
                 os.path.join(place["source"], "run")]
    if os.name != "nt":
        spellings.remove(str(prod).upper() + os.sep + "run" + os.sep)
    for work in spellings:
        host = FakeHost()
        with pytest.raises(AR.Refused, match="may not be, or lie inside"):
            AR.run(place["source"], work, place["exe"], host=host)
        assert host.events == []
    assert AR.inside(str(prod), str(prod)) and AR.inside(str(prod) + os.sep, str(prod))
    assert not AR.inside(str(prod) + "_copy", str(prod))             # a sibling with a longer name is another folder
    with pytest.raises(AR.Refused, match="not a folder"):
        AR.run(str(place["tmp"] / "missing"), place["work"], place["exe"], host=FakeHost())
    with pytest.raises(AR.Refused, match="no runtime executable"):
        AR.run(place["source"], place["work"], str(place["tmp"] / "nope.exe"), host=FakeHost())
    monkeypatch.undo()
    assert AR.PRODUCTION_REGISTRY == os.path.join(ROOT, "state", "research_registry")


# ---------------------------------------------------------------------------------------------- failures still clean up
@pytest.mark.parametrize("knobs,problem,ran_cycle", [
    (dict(ready=False), "runtime_ready", False),
    (dict(digest="7f3251fa6878" + "0" * 52), "model_digest", False),                 # the tag's other build
    (dict(cycle_exit=15), "cycle_exit_code", True),
    (dict(cycle_exit=0, write_report=False), "one_cycle_report", True),
    (dict(lease_device="cpu"), "lease_granted_cuda", True),
    (dict(placements={"hypothesis": dict(GOOD)}), "every_task_generated", True),
    (dict(placements={"hypothesis": dict(GOOD), "review": dict(GOOD, where="split", gpu_fraction=0.62),
                      "recommendation": dict(GOOD)}), "placement_gpu_in_full", True),
    (dict(placements={"hypothesis": dict(GOOD), "review": dict(GOOD, where="cpu", gpu_fraction=0.0),
                      "recommendation": dict(GOOD)}), "placement_gpu_in_full", True),
    (dict(placements={"hypothesis": dict(GOOD), "review": None, "recommendation": dict(GOOD)}),
     "placement_gpu_in_full", True),
    (dict(unloads=False), "model_unloaded", True),
])
def test_a_failed_check_fails_the_run_and_the_runtime_is_still_shut_down(place, knobs, problem, ran_cycle):
    host = FakeHost(**knobs)
    rec = go(place, host)
    assert rec["ok"] is False and rec["problems"] == [problem] and rec["checks"][problem]["ok"] is False
    assert host.events == ["start"] + (["cycle"] if ran_cycle else []) + ["stop"]
    assert host.proc.running is False and host.ollama_processes() == [] and not host.listening()
    for after in ("no_ollama_process_left", "no_listener_left", "vram_back_at_idle", "source_unchanged"):
        assert rec["checks"][after]["ok"] is True
    assert json.load(open(os.path.join(place["work"], "runner_record.json"), encoding="utf-8"))["ok"] is False


def test_an_error_inside_the_run_is_recorded_and_the_runtime_is_still_shut_down(place):
    class Breaks(FakeHost):
        def run_cycle(self, argv, log_path, timeout):
            self.events.append("cycle")
            raise OSError("disk full")
    host = Breaks()
    rec = go(place, host)
    assert rec["ok"] is False and rec["problems"] == ["error: OSError: disk full"]
    assert host.events == ["start", "cycle", "stop"] and host.proc.running is False


def test_leftovers_after_shutdown_and_a_changed_source_fail_the_run(place):
    stuck = go(place, FakeHost(stop_works=False))
    assert stuck["ok"] is False and stuck["problems"] == ["no_ollama_process_left", "no_listener_left"]
    assert stuck["checks"]["no_ollama_process_left"]["detail"] == [{"name": "ollama.exe", "pid": Proc.pid}]
    held = go(place, FakeHost(vram_after=780 + 201), work=str(place["tmp"] / "run2"))
    assert held["problems"] == ["vram_back_at_idle"] and held["checks"]["vram_back_at_idle"]["detail"]["after_mib"] == 981
    edge = go(place, FakeHost(vram_after=780 + 200), work=str(place["tmp"] / "run3"))
    assert edge["ok"] is True
    target = os.path.join(place["source"], "registry.jsonl")
    changed = go(place, FakeHost(edit_source=target), work=str(place["tmp"] / "run4"))
    assert changed["ok"] is False and changed["problems"] == ["source_unchanged"]


def test_the_tree_hash_sees_every_byte_and_treats_lock_files_by_name(place):
    a = AR.tree_sha256(place["source"])
    assert a["files"] == 3 and a["by_file"]["registry.lock"] == "lock" and len(a["by_file"]["registry.jsonl"]) == 64
    with open(os.path.join(place["source"], "registry.lock"), "ab") as f:
        f.write(b"held")
    assert AR.tree_sha256(place["source"])["sha256"] == a["sha256"]
    with open(os.path.join(place["source"], "manifests", "XR-000001.json"), "ab") as f:
        f.write(b" ")
    assert AR.tree_sha256(place["source"])["sha256"] != a["sha256"]
    os.remove(os.path.join(place["source"], "registry.lock"))
    assert AR.tree_sha256(place["source"])["files"] == 2


# ---------------------------------------------------------------------------------------------- command line
def test_the_command_line_reports_refusals_failures_and_success_with_stable_exit_codes(place, monkeypatch, capsys):
    argv = ["run", "--source", place["source"], "--work", place["work"], "--ollama", place["exe"]]
    hosts = iter([FakeHost(existing=[{"name": "ollama.exe", "pid": 77}]), FakeHost(unloads=False), FakeHost()])
    monkeypatch.setattr(AR, "Host", lambda: next(hosts))
    assert AR.main(argv) == AR.EXIT_REFUSED == 15
    assert json.loads(capsys.readouterr().out)["status"] == "REFUSED"
    assert AR.main(argv) == AR.EXIT_FAILED == 2
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "FAILED" and out["problems"] == ["model_unloaded"] and out["checks"]["model_unloaded"] is False
    argv[4] = str(place["tmp"] / "run2")
    assert AR.main(argv) == AR.EXIT_OK == 0
    assert json.loads(capsys.readouterr().out)["status"] == "OK"


# ---------------------------------------------------------------------------------------------- boundary
def test_the_runner_only_addresses_loopback_and_only_its_own_process():
    src = open(os.path.join(ROOT, "research", "assistant_runner.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    assert mods <= {"__future__", "argparse", "hashlib", "json", "os", "shutil", "socket", "subprocess", "sys",
                    "time", "urllib.error", "urllib.request", "typing", "gpu_lease"}, mods
    for word in ("ccxt", "trade_execution", "paper_trader", "coinex", "requests", "0.0.0.0", "experiment_registry",
                 "schtasks", "Register-ScheduledTask", "ollama pull", "ollama rm", "shell=True", "rmtree", "os.remove"):
        assert word not in src, word
    assert (AR.HOST, AR.PORT, AR.URL) == ("127.0.0.1", 11434, "http://127.0.0.1:11434") and "ProxyHandler({})" in src
    # the only process ever stopped is the one handed back by start_server: by pid, never by image name
    assert src.count("taskkill") == 1 and '"/PID", str(proc.pid)' in src and "/IM" not in src
    commands = [n.args[0].elts[0].value for n in ast.walk(tree) if isinstance(n, ast.Call)
                and getattr(n.func, "attr", "") in ("run", "Popen") and n.args and isinstance(n.args[0], ast.List)
                and isinstance(n.args[0].elts[0], ast.Constant)]
    assert sorted(commands) == ["ps", "taskkill", "tasklist"]        # plus [exe, "serve"] and the cycle (python)
    assert "[exe, \"serve\"]" in src
    users = []
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in (".git", ".venv", "venv", "__pycache__", "tests", "state", "data")]
        for fn in files:
            if fn.endswith(".py") and fn != "assistant_runner.py":
                text = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if "import assistant_runner" in text or "from assistant_runner" in text:
                    users.append(fn)
    assert users == []
