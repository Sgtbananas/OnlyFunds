"""The shared GPU lease: exclusivity, fail-closed training lease, quiet window, loaded-model detection, re-export.

No GPU and no model runtime are used: nvidia-smi, the process list, /api/ps and the clock are all injected.
"""
import ast
import io
import os
import subprocess
import sys
import time
import urllib.error
from datetime import datetime, timezone

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))
import gpu_lease as GL  # noqa: E402
import local_ai as LA  # noqa: E402


def status(free, total=8192):
    return lambda: {"name": "NVIDIA GeForce RTX 3060 Ti", "total_mib": total, "used_mib": total - free,
                    "free_mib": free, "driver": "621.01"}


DESKTOP = [{"pid": 4, "name": r"C:\Windows\explorer.exe"}, {"pid": 5, "name": r"C:\Program Files\Parsec\parsecd.exe"}]


def training(tmp_path, free=7000, procs=(), loaded=(), window="", need=512, **kw):
    return GL.training_lease(need, lock_path=str(tmp_path / "gpu.lock"), status_fn=status(free) if free else lambda: None,
                             procs_fn=lambda: list(procs), loaded_fn=lambda: list(loaded), window_fn=lambda: window,
                             lock_wait_s=0.3, **kw)


def utc(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------------------------------------- training lease
def test_the_training_lease_grants_cuda_only_and_records_what_it_checked(tmp_path):
    lease = training(tmp_path, procs=DESKTOP + [{"pid": os.getpid(), "name": sys.executable}])
    assert lease.allow_cpu is False
    with lease as g:
        assert g.device == "cuda"                      # desktop applications and this process are not GPU jobs
        rec = g.record
        assert rec["need_mib"] == 512 and rec["reserve_mib"] == GL.VRAM_RESERVE_MIB and rec["gpu"]["free_mib"] == 7000
        assert rec["other_cuda_python_processes"] == [] and rec["other_runtime_processes"] == []
        assert rec["runtime_loaded_models"] == [] and rec["quiet_window"] is None
        assert "released_utc" not in rec
    assert lease.record["released_utc"] and lease.record["gpu_after"]["free_mib"] == 7000


@pytest.mark.parametrize("kw,reason", [
    (dict(free=0), "no NVIDIA GPU"),
    (dict(free=1500), "below the need"),                                           # 1500 - 1024 reserve < 512
    (dict(procs=[{"pid": 999999, "name": r"C:\Python39\python.exe"}]), "another Python process"),
    (dict(procs=[{"pid": 888, "name": r"C:\Users\x\AppData\Local\Programs\Ollama-standalone\ollama.exe"}]),
     "model runtime process"),
    (dict(procs=[{"pid": 889, "name": "/usr/local/bin/ollama_llama_server"}]), "model runtime process"),
    (dict(loaded=["qwen3.5:4b"]), "model loaded (qwen3.5:4b)"),
    (dict(loaded=["unreadable (/api/ps answered 500)"]), "model loaded (unreadable"),
    (dict(window="inside the quiet window 11:15-12:45"), "quiet window"),
])
def test_a_declared_cuda_job_is_refused_and_never_moved_to_the_cpu(tmp_path, kw, reason):
    lease = training(tmp_path, **kw)
    with pytest.raises(GL.GpuBusy, match=reason.replace("(", r"\(").replace(")", r"\)")):
        with lease:
            raise AssertionError("the job must not start")
    assert lease.record == {} and lease._lock is None
    with training(tmp_path) as again:                  # the refusal released the lock
        assert again.device == "cuda"


def test_the_vram_check_is_the_declared_need_plus_the_reserve(tmp_path):
    with training(tmp_path, free=1536, need=512) as g:                              # exactly need + reserve
        assert g.device == "cuda"
    with pytest.raises(GL.GpuBusy, match="free VRAM 1535 MiB minus reserve 1024 is below the need 512"):
        with training(tmp_path, free=1535, need=512):
            pass


def test_the_assistants_own_lease_is_unchanged_by_the_stricter_checks(tmp_path):
    lock = str(tmp_path / "gpu.lock")
    ollama = [{"pid": 888, "name": r"C:\x\ollama.exe"}]
    with LA.GpuLease(lock, status_fn=status(7000), procs_fn=lambda: ollama) as g:   # its own runtime is no rival
        assert g.device == "cuda" and "other_runtime_processes" not in g.record and "quiet_window" not in g.record
    assert g.need == LA.LLM_VRAM_NEED_MIB and g.allow_cpu is True
    with LA.GpuLease(lock, status_fn=status(3000), procs_fn=lambda: []) as g:       # and it may still use the CPU
        assert g.device == "cpu"
    strict = LA.GpuLease(lock, allow_cpu=False, status_fn=status(7000), procs_fn=lambda: ollama,
                         count_runtime_processes=True, window_fn=lambda: "")
    with pytest.raises(LA.GpuBusy, match="model runtime process"):                  # the same checks, when asked for
        with strict:
            pass


# ---------------------------------------------------------------------------------------------- the lock
HOLD = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
from core.research_engine.jobs import instance_lock
lock = instance_lock(sys.argv[2])
assert lock.acquire()
print("held", flush=True)
time.sleep(float(sys.argv[3]))
"""


def test_one_job_at_a_time_and_a_killed_holder_frees_the_lock(tmp_path):
    lock = str(tmp_path / "gpu.lock")
    p = subprocess.Popen([sys.executable, "-B", "-c", HOLD, ROOT, lock, "60"], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "held"
        t0 = time.monotonic()
        with pytest.raises(GL.GpuBusy, match="another GPU job holds"):
            with training(tmp_path):
                raise AssertionError("two jobs held the GPU")
        assert time.monotonic() - t0 < 5                                            # refused within its wait
        with pytest.raises(LA.GpuBusy, match="another GPU job holds"):              # the assistant contends for the
            with LA.GpuLease(lock, lock_wait_s=0.3, status_fn=status(7000), procs_fn=lambda: []):   # same lock
                pass
    finally:
        p.kill()                                                                    # the holder dies without releasing
        p.wait(timeout=30)
    end = time.monotonic() + 10
    while True:
        try:
            with training(tmp_path) as g:
                assert g.device == "cuda"
            break
        except GL.GpuBusy:
            assert time.monotonic() < end, "the lock outlived its dead holder"
            time.sleep(0.1)


def test_the_lock_is_released_when_the_job_raises_and_the_budget_is_cooperative(tmp_path):
    with pytest.raises(ZeroDivisionError):
        with training(tmp_path) as g:
            1 / 0
    assert g._lock is None and g.record["released_utc"]
    with training(tmp_path, time_budget_s=0.2) as g:
        g.check_time()
        time.sleep(0.3)
        with pytest.raises(GL.LeaseTimeout, match="time budget"):
            g.check_time()
    with LA.GpuLease(str(tmp_path / "gpu.lock"), time_budget_s=0.0, status_fn=status(7000), procs_fn=lambda: []) as g:
        with pytest.raises(LA.InferenceTimeout, match="time budget"):               # the assistant's own error type
            g.check_time()


# ---------------------------------------------------------------------------------------------- quiet window
@pytest.mark.parametrize("when,inside", [
    ("2026-11-14T00:14:59", False), ("2026-11-14T00:15:00", True),                  # 11:15 Sydney (UTC+11 in November)
    ("2026-11-14T01:00:00", True), ("2026-11-14T01:44:59", True), ("2026-11-14T01:45:00", False),
    ("2026-11-14T04:00:00", False),
    ("2026-07-14T00:30:00", False), ("2026-07-14T01:15:00", True),                  # UTC+10 in July
    ("2026-07-14T02:44:00", True), ("2026-07-14T02:45:00", False),
])
def test_the_quiet_window_is_1115_to_1245_sydney_wall_clock(when, inside):
    reason = GL.quiet_window_reason(utc(when))
    assert bool(reason) is inside
    if inside:
        assert "11:15-12:45 Australia/Sydney" in reason and "do not take the lease" in reason


def test_the_quiet_window_needs_an_aware_time_and_defaults_to_the_clock():
    with pytest.raises(ValueError):
        GL.quiet_window_reason(datetime(2026, 11, 14, 0, 30))
    assert GL.quiet_window_reason() in ("", GL.quiet_window_reason(datetime.now(timezone.utc)))
    sydney_noon_from_perth = datetime.fromisoformat("2026-11-14T09:00:00+08:00")    # 12:00 in Sydney
    assert GL.quiet_window_reason(sydney_noon_from_perth)


# ---------------------------------------------------------------------------------------------- loaded models
class Opener:
    def __init__(self, body=None, error=None):
        self.body, self.error, self.urls = body, error, []

    def open(self, url, timeout=None):
        self.urls.append(url)
        if self.error:
            raise self.error
        return io.BytesIO(self.body)


def test_loaded_models_are_read_from_the_loopback_runtime_only():
    o = Opener(b'{"models": [{"name": "qwen3.5:4b", "size": 5, "size_vram": 5}, {"model": "other"}]}')
    assert GL.runtime_loaded(o) == ["qwen3.5:4b", "other"] and o.urls == ["http://127.0.0.1:11434/api/ps"]
    assert GL.runtime_loaded(Opener(b'{"models": []}')) == [] and GL.runtime_loaded(Opener(b"{}")) == []
    assert GL.runtime_loaded(Opener(error=urllib.error.URLError(ConnectionRefusedError(10061)))) == []   # no runtime
    assert GL.runtime_loaded(Opener(error=ConnectionRefusedError(10061))) == []
    # an answer that cannot be read is treated as a loaded model, never as an idle GPU
    assert GL.runtime_loaded(Opener(b"<html>"))[0].startswith("unreadable")
    assert GL.runtime_loaded(Opener(b"[1, 2]"))[0].startswith("unreadable")
    err = urllib.error.HTTPError(GL.RUNTIME_PS_URL, 500, "boom", {}, io.BytesIO(b""))
    assert GL.runtime_loaded(Opener(error=err)) == ["unreadable (/api/ps answered 500)"]


def test_nvidia_smi_is_parsed_or_reported_missing():
    class R:
        def __init__(self, out, code=0):
            self.stdout, self.returncode = out, code

    assert GL.gpu_status(lambda *a, **k: R("NVIDIA GeForce RTX 3060 Ti, 8192, 581, 7611, 621.01\n"))["free_mib"] == 7611
    assert GL.gpu_status(lambda *a, **k: R("", 9)) is None and GL.gpu_status(lambda *a, **k: R("garbage\n")) is None

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    assert GL.gpu_status(missing) is None and GL.compute_processes(missing) == []
    listed = "1672, C:\\x\\WindowsTerminal.exe\n3236, C:\\py\\python.exe\n77, C:\\o\\ollama.exe\nnot a row\n"
    procs = GL.compute_processes(lambda *a, **k: R(listed))
    assert [p["pid"] for p in procs] == [1672, 3236, 77]
    assert [bool(GL.PYTHON_PROCESS.search(p["name"])) for p in procs] == [False, True, False]
    assert [bool(GL.OLLAMA_PROCESS.search(p["name"])) for p in procs] == [False, False, True]
    assert not GL.OLLAMA_PROCESS.search(r"C:\ollama\tools\python.exe")              # a folder name is not the process


# ---------------------------------------------------------------------------------------------- one shared lease
def test_local_ai_re_exports_the_shared_lease_with_its_own_error_types():
    assert LA.gpu_status is GL.gpu_status and LA.compute_processes is GL.compute_processes and LA._smi is GL._smi
    assert issubclass(LA.GpuLease, GL.GpuLease) and LA.DEFAULT_GPU_LOCK == GL.DEFAULT_GPU_LOCK
    assert LA.VRAM_RESERVE_MIB == GL.VRAM_RESERVE_MIB == 1024
    assert issubclass(LA.GpuBusy, GL.GpuBusy) and issubclass(LA.GpuBusy, LA.LocalAIError)
    assert LA.GpuLease.busy_error is LA.GpuBusy and LA.GpuLease.timeout_error is LA.InferenceTimeout
    assert GL.DEFAULT_GPU_LOCK.endswith(os.path.join("state", "gpu", "gpu.lock"))


def test_the_lease_module_runs_only_nvidia_smi_and_talks_only_to_the_loopback_runtime():
    src = open(os.path.join(ROOT, "research", "gpu_lease.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    assert mods <= {"__future__", "json", "os", "re", "subprocess", "sys", "time", "urllib.error", "urllib.request",
                    "datetime", "typing", "pytz", "core.research_engine.jobs"}, mods
    for word in ("torch", "ccxt", "trade_execution", "paper_trader", "coinex", "requests", "socket", "0.0.0.0",
                 "os.environ", "kill", "terminate", "taskkill"):
        assert word not in src, word
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    attrs = {c.func.attr for c in calls if isinstance(c.func, ast.Attribute)}
    assert not attrs & {"system", "popen", "Popen", "check_output", "call", "startfile"}
    runs = [c for c in calls if getattr(c.func, "id", None) == "run"]
    assert len(runs) == 1 and runs[0].args[0].left.elts[0].value == "nvidia-smi"     # ["nvidia-smi"] + fixed args
    assert GL.RUNTIME_PS_URL == "http://127.0.0.1:11434/api/ps" and src.count("http://") == 1
    assert "ProxyHandler({})" in src
    users = []
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in (".git", ".venv", "venv", "__pycache__", "tests", "state", "data")]
        for fn in files:
            if fn.endswith(".py") and fn != "gpu_lease.py":
                text = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if "import gpu_lease" in text or "from gpu_lease" in text:
                    users.append(fn)
    assert sorted(users) == ["assistant_runner.py", "compute_device.py", "local_ai.py"]
