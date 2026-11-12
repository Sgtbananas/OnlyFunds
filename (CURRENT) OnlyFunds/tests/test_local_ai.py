"""Local AI adapter (research/local_ai.py): offline. The "runtime" is a fake Ollama server on 127.0.0.1 started by the
test; nothing contacts an external host and no real model is needed."""
import ast
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))
import local_ai as LA  # noqa: E402

MODEL = "qwen3.5:4b"
OK = json.dumps({"answer": "ok"})


class FakeOllama:
    """Just enough of the Ollama HTTP API, on a free loopback port."""

    def __init__(self, responder=None, oom_on_gpu=False, delay=0.0, models=(MODEL,)):
        self.responder = responder or (lambda body: OK)
        self.oom_on_gpu, self.delay, self.models = oom_on_gpu, delay, list(models)
        self.requests, self.loaded = [], set()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                fake.requests.append(("GET", self.path, None))
                if self.path == "/api/version":
                    return self._send(200, {"version": "0.12.0-fake"})
                if self.path == "/api/tags":
                    return self._send(200, {"models": [{"name": m, "model": m, "digest": "d" * 64,
                                                        "size": 4_000_000_000,
                                                        "details": {"family": "qwen35", "parameter_size": "4.2B",
                                                                    "quantization_level": "Q4_K_M", "format": "gguf"}}
                                                       for m in fake.models]})
                if self.path == "/api/ps":
                    return self._send(200, {"models": [{"name": m, "size": 4_400_000_000, "size_vram": 4_400_000_000}
                                                       for m in sorted(fake.loaded)]})
                return self._send(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                fake.requests.append(("POST", self.path, body))
                if self.path == "/api/show":
                    return self._send(200, {"details": {"family": "qwen35", "parameter_size": "4.2B",
                                                        "quantization_level": "Q4_K_M", "format": "gguf"},
                                            "license": "Apache License\nVersion 2.0, January 2004"})
                if self.path == "/api/generate":
                    if body.get("keep_alive") == 0:
                        fake.loaded.discard(body["model"])
                    return self._send(200, {"done": True})
                if self.path == "/api/chat":
                    if fake.delay:
                        time.sleep(fake.delay)
                    if fake.oom_on_gpu and body.get("options", {}).get("num_gpu") != 0:
                        return self._send(500, {"error": "CUDA error: out of memory"})
                    fake.loaded.add(body["model"])
                    return self._send(200, {"message": {"role": "assistant", "content": fake.responder(body)},
                                            "eval_count": 120, "eval_duration": 2_000_000_000,
                                            "prompt_eval_count": 50, "total_duration": 3_000_000_000,
                                            "load_duration": 1_000_000_000})
                return self._send(404, {"error": "not found"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake():
    servers = []

    def make(**kw):
        s = FakeOllama(**kw)
        servers.append(s)
        return s
    yield make
    for s in servers:
        s.close()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def no_check(obj):
    return []


# ---------------------------------------------------------------------------------------------- local only
def test_only_loopback_runtimes_are_accepted_and_nothing_else_is_contacted(monkeypatch):
    calls = []
    monkeypatch.setattr(socket.socket, "connect", lambda self, addr: calls.append(addr))
    for bad in ("http://10.0.0.5:11434", "http://example.com:11434", "https://127.0.0.1:11434",
                "http://user:pw@127.0.0.1:11434", "http://127.0.0.1:11434/api", "http://0.0.0.0:11434",
                "http://192.168.1.2", "ftp://127.0.0.1", "http://127.0.0.1:11434?x=1"):
        with pytest.raises(LA.NotLocal):
            LA.OllamaBackend(bad)
    assert calls == []                                          # refused before any connection
    assert LA.loopback_url("http://localhost:1234") == "http://127.0.0.1:1234"
    assert LA.loopback_url("http://127.0.0.1") == "http://127.0.0.1:11434"
    assert LA.loopback_url("http://[::1]:11434") == "http://[::1]:11434"


def test_the_ollama_backend_reports_the_model_and_runs_structured_chat(fake):
    f = fake()
    b = LA.OllamaBackend(f.url, MODEL)
    av = b.available()
    assert av["reachable"] and av["model_present"] and av["runtime_version"] == "0.12.0-fake"
    ident = b.identify()
    assert ident["backend"] == "ollama" and ident["model"] == MODEL and ident["model_digest"] == "d" * 64
    assert ident["quantization"] == "Q4_K_M" and ident["parameters"] == "4.2B"
    assert ident["licence_first_line"] == "Apache License" and len(ident["licence_sha256"]) == 64
    assert ident["verified_reference"]["licence"] == "Apache-2.0"
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    client = LA.LocalAIClient(b, LA.GenerationParams(temperature=0.1, max_tokens=64, seed=3))
    out = client.generate_json("t", "sys", "user", schema, lambda o: [] if o.get("answer") == "ok" else ["bad"])
    assert out["output"] == {"answer": "ok"} and out["device"] == "cuda"
    assert out["attempts"][0]["stats"]["tokens_per_s"] == 60.0
    chat = [r[2] for r in f.requests if r[1] == "/api/chat"][0]
    assert chat["format"] == schema and chat["think"] is False and chat["stream"] is False
    assert chat["options"] == {"temperature": 0.1, "num_predict": 64, "seed": 3, "num_ctx": 16384}   # GPU offload
    cpu = LA.LocalAIClient(b, LA.GenerationParams(device="cpu"))
    cpu.generate_json("t", "s", "u", schema, no_check)
    assert [r[2] for r in f.requests if r[1] == "/api/chat"][-1]["options"]["num_gpu"] == 0


def test_the_model_is_unloaded_and_its_memory_released_after_use(fake):
    f = fake()
    b = LA.OllamaBackend(f.url, MODEL)
    client = LA.LocalAIClient(b)
    client.generate_json("t", "s", "u", {"type": "object"}, no_check)
    assert [m["model"] for m in b.loaded()] == [MODEL] and b.loaded()[0]["size_vram"] > 0
    assert client.unload() is True
    assert b.loaded() == []
    assert any(r[1] == "/api/generate" and r[2] == {"model": MODEL, "keep_alive": 0} for r in f.requests)


def test_environment_proxies_are_never_used(fake, monkeypatch):
    f = fake()
    for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY"):
        monkeypatch.setenv(k, "http://203.0.113.9:3128")       # a proxy would be an external connection
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    assert LA.OllamaBackend(f.url, MODEL).available()["reachable"]


def test_without_a_runtime_nothing_is_substituted(fake):
    b = LA.OllamaBackend(f"http://127.0.0.1:{free_port()}", MODEL)
    av = b.available()
    assert av["reachable"] is False and "no local AI runtime" in av["reason"]
    with pytest.raises(LA.RuntimeUnavailable):
        b.identify()
    with pytest.raises(LA.RuntimeUnavailable):
        LA.LocalAIClient(b).generate_json("t", "s", "u", {"type": "object"}, no_check)
    f = fake(models=("other:1b",))
    with pytest.raises(LA.RuntimeUnavailable, match="not present"):
        LA.OllamaBackend(f.url, MODEL).identify()                # the model is not downloaded: no stand-in


# ---------------------------------------------------------------------------------------------- limits
def test_out_of_memory_on_the_gpu_retries_once_on_the_cpu_and_records_it(fake):
    f = fake(oom_on_gpu=True)
    b = LA.OllamaBackend(f.url, MODEL)
    client = LA.LocalAIClient(b, LA.GenerationParams(retries=1))
    out = client.generate_json("t", "s", "u", {"type": "object"}, no_check)
    assert out["device"] == "cpu" and out["attempts"][0] == {"attempt": 1, "device": "cuda", "error": "out of memory"}
    assert client.devices_used == ["cpu"]
    with pytest.raises(LA.OutOfMemory):
        LA.LocalAIClient(b, allow_cpu_fallback=False).generate_json("t", "s", "u", {"type": "object"}, no_check)


def test_timeouts_and_retry_limits_hold(fake):
    f = fake(delay=2.5)
    b = LA.OllamaBackend(f.url, MODEL)
    t0 = time.monotonic()
    with pytest.raises(LA.InferenceTimeout, match="2 attempt"):
        LA.LocalAIClient(b, LA.GenerationParams(timeout_s=1, retries=1)).generate_json(
            "t", "s", "u", {"type": "object"}, no_check)
    assert time.monotonic() - t0 < 8
    mock = LA.MockBackend(lambda *a: OK, delay_s=5)
    with pytest.raises(LA.InferenceTimeout):
        LA.LocalAIClient(mock, LA.GenerationParams(timeout_s=1, retries=0)).generate_json(
            "t", "s", "u", {}, no_check)
    with pytest.raises(LA.LocalAIError, match="outside their allowed limits"):
        LA.LocalAIClient(mock, LA.GenerationParams(retries=9))
    for bad in (dict(temperature=3.0), dict(max_tokens=10 ** 6), dict(timeout_s=0), dict(device="tpu")):
        with pytest.raises(LA.LocalAIError):
            LA.GenerationParams(**bad).check()


def test_input_and_output_limits_and_malformed_output_are_refused():
    seen = []
    texts = iter(["not json", "[1, 2]", "x" * 50_000, "<think>step</think>" + OK])
    mock = LA.MockBackend(lambda *a: next(texts))
    client = LA.LocalAIClient(mock, LA.GenerationParams(retries=3), max_input_chars=1000, max_output_chars=40_000,
                              log=seen.append)
    with pytest.raises(LA.LocalAIError, match="exceeds"):
        client.generate_json("t", "s" * 600, "u" * 600, {}, no_check)
    assert mock.calls == []                                       # refused before the model was called
    out = client.generate_json("t", "s", "u", {}, no_check)
    assert out["output"] == {"answer": "ok"} and len(out["attempts"]) == 4      # the think block is stripped
    assert out["attempts"][0]["errors"] == ["output is not valid JSON"]
    assert out["attempts"][1]["errors"] == ["output must be a JSON object"]
    assert "exceeds" in out["attempts"][2]["errors"][0]
    assert len(seen) == 3


def test_invalid_output_is_retried_then_refused():
    replies = iter([json.dumps({"answer": "no"}), OK])
    client = LA.LocalAIClient(LA.MockBackend(lambda *a: next(replies)), LA.GenerationParams(retries=1))
    check = lambda o: [] if o.get("answer") == "ok" else ["wrong answer"]   # noqa: E731
    assert client.generate_json("t", "s", "u", {}, check)["output"] == {"answer": "ok"}
    always_bad = LA.MockBackend(lambda *a: json.dumps({"answer": "no"}))
    with pytest.raises(LA.InvalidOutput) as e:
        LA.LocalAIClient(always_bad, LA.GenerationParams(retries=2)).generate_json("t", "s", "u", {}, check)
    assert len(always_bad.calls) == 3 and e.value.errors == ["wrong answer"]


def test_errors_are_logged_without_credentials(monkeypatch):
    monkeypatch.setenv("OF2_FAKE_API_KEY", "sk-fake-value-1234567890")
    s = LA.scrub("failed: Authorization: Bearer abc.def token=xyz789 sk-fake-value-1234567890 api_key=QQQ")
    assert "sk-fake-value-1234567890" not in s and "abc.def" not in s and "xyz789" not in s and "QQQ" not in s
    logs = []
    mock = LA.MockBackend(lambda *a: "", failures=[LA.InferenceTimeout("timed out with token=SECRET123")])
    with pytest.raises(LA.InvalidOutput):
        LA.LocalAIClient(mock, LA.GenerationParams(retries=1), log=logs.append).generate_json("t", "s", "u", {},
                                                                                             no_check)
    assert logs and all("SECRET123" not in json.dumps(x) for x in logs)


# ---------------------------------------------------------------------------------------------- GPU coordination
def status(free, total=8192):
    return lambda: {"name": "NVIDIA GeForce RTX 3060 Ti", "total_mib": total, "used_mib": total - free,
                    "free_mib": free, "driver": "621.01"}


def test_the_gpu_lease_budgets_vram_respects_other_gpu_jobs_and_records_the_device(tmp_path):
    lock = str(tmp_path / "gpu.lock")
    with LA.GpuLease(lock, need_mib=4600, status_fn=status(7000), procs_fn=lambda: []) as g:
        assert g.device == "cuda" and g.record["gpu"]["free_mib"] == 7000
    assert g.record["released_utc"] and g.record["gpu_after"]["free_mib"] == 7000
    with LA.GpuLease(lock, need_mib=4600, status_fn=status(5000), procs_fn=lambda: []) as g:
        assert g.device == "cpu" and "below the need" in g.record["reason"]       # 5000 - 1024 reserve < 4600
    with pytest.raises(LA.GpuBusy, match="below the need"):
        with LA.GpuLease(lock, need_mib=4600, allow_cpu=False, status_fn=status(5000), procs_fn=lambda: []):
            pass
    xgb = [{"pid": 999999, "name": r"C:\Python39\python.exe"}, {"pid": 4, "name": "explorer.exe"}]
    with LA.GpuLease(lock, status_fn=status(7900), procs_fn=lambda: xgb) as g:
        assert g.device == "cpu" and "999999" in g.record["reason"]               # a training job holds the GPU
    with LA.GpuLease(lock, status_fn=lambda: None, procs_fn=lambda: []) as g:
        assert g.device == "cpu" and "no NVIDIA GPU" in g.record["reason"]
    with LA.GpuLease(lock, time_budget_s=0.2, status_fn=status(7000), procs_fn=lambda: []) as g:
        g.check_time()
        time.sleep(0.3)
        with pytest.raises(LA.InferenceTimeout, match="time budget"):
            g.check_time()


HOLD = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
from core.research_engine.jobs import instance_lock
lock = instance_lock(sys.argv[2])
assert lock.acquire()
print("held", flush=True)
time.sleep(float(sys.argv[3]))
"""


def test_the_gpu_lock_admits_one_job_at_a_time_across_processes(tmp_path):
    lock = str(tmp_path / "gpu.lock")
    p = subprocess.Popen([sys.executable, "-B", "-c", HOLD, ROOT, lock, "3"], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "held"
        with pytest.raises(LA.GpuBusy, match="another GPU job"):
            with LA.GpuLease(lock, lock_wait_s=0.3, status_fn=status(7000), procs_fn=lambda: []):
                pass
    finally:
        p.wait(timeout=30)
    with LA.GpuLease(lock, lock_wait_s=0.3, status_fn=status(7000), procs_fn=lambda: []) as g:
        assert g.device == "cuda"


def test_nvidia_smi_output_is_parsed_or_reported_missing():
    class R:
        def __init__(self, out, code=0):
            self.stdout, self.returncode = out, code

    assert LA.gpu_status(lambda *a, **k: R("NVIDIA GeForce RTX 3060 Ti, 8192, 581, 7611, 621.01\n")) == {
        "name": "NVIDIA GeForce RTX 3060 Ti", "total_mib": 8192, "used_mib": 581, "free_mib": 7611, "driver": "621.01"}

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    assert LA.gpu_status(missing) is None and LA.compute_processes(missing) == []
    assert LA.gpu_status(lambda *a, **k: R("", 9)) is None
    assert LA.compute_processes(lambda *a, **k: R("1672, C:\\x\\WindowsTerminal.exe\n3236, C:\\py\\python.exe\n")) == [
        {"pid": 1672, "name": "C:\\x\\WindowsTerminal.exe"}, {"pid": 3236, "name": "C:\\py\\python.exe"}]


# ---------------------------------------------------------------------------------------------- isolation
def test_the_adapter_only_talks_http_to_loopback_and_runs_only_nvidia_smi():
    src = open(os.path.join(ROOT, "research", "local_ai.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    assert mods <= {"__future__", "ipaddress", "json", "os", "re", "subprocess", "sys", "time", "urllib.error",
                    "urllib.parse", "urllib.request", "dataclasses", "typing", "core.research_engine.jobs"}, mods
    for word in ("ccxt", "trade_execution", "paper_trader", "coinex", "market_intake", "paper_access", "requests",
                 "openai", "anthropic", "huggingface_hub", "socket.create_connection"):
        assert word not in src, word
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    builtins = {c.func.id for c in calls if isinstance(c.func, ast.Name)}
    attrs = {c.func.attr for c in calls if isinstance(c.func, ast.Attribute)}
    assert not builtins & {"eval", "exec", "compile", "__import__"}             # (re.compile is an attribute)
    assert not attrs & {"system", "popen", "Popen", "check_output", "call", "startfile"}
    runs = [c for c in calls if getattr(c.func, "id", None) == "run"]
    assert len(runs) == 1 and isinstance(runs[0].args[0], ast.BinOp)            # ["nvidia-smi"] + fixed args
    assert runs[0].args[0].left.elts[0].value == "nvidia-smi"
    assert "ProxyHandler({})" in src and "loopback_url(url)" in src


# ---------------------------------------------------------------------------------------------- end to end
def test_a_full_assistant_cycle_through_the_ollama_client_unloads_and_records_the_device(fake, tmp_path):
    import experiment_registry as XR
    import research_assistant as RA
    reg = XR.Registry(str(tmp_path / "reg"))
    reg.init()
    pid = reg.register_protocol({"schema": XR.SCHEMA, "kind": "protocol", "name": "p", "gates": {"dsr_min": 0.95},
                                 "statistical_procedure": "s", "multiplicity": "m", "effective_trials_method": None,
                                 "costs": {"fee": 0.002}, "validation_windows": [], "approved_by": "test",
                                 "approval_ref": "test"})["protocol_id"]
    for n in (20, 40):
        params = {"btc": 0, "entry_n": n, "exit_n": 10}
        x = reg.register_experiment({"schema": XR.SCHEMA, "kind": "experiment", "hypothesis": "h",
                                     "experiment_kind": "specialist", "family": "breakout", "params": params,
                                     "universe": "u", "code_hashes": {"x": "a" * 64},
                                     "data_fingerprints": {"panel": str(n) * 32}, "feature_version": "v1",
                                     "data_role": XR.EXPLORATION, "data_window": {"from": "2019-01-01",
                                                                                  "to": "2024-12-31"},
                                     "selection_rule": "fixed", "costs": {"per_side_bps": 10}, "protocol_id": pid,
                                     "evidence_class": XR.EXPLORATORY})["exp_id"]
        reg.record_outcome(x, "completed", {"dev_sharpe": n / 40, "val_sharpe": n / 80, "trades": 200})

    def respond(body):
        user = body["messages"][1]["content"]
        task = "hypothesis" if "TASK: propose" in user else "review" if "TASK: review" in user else "recommendation"
        return RA.mock_responder(task, body["messages"][0]["content"], user, body["format"])
    f = fake(responder=respond)
    lease = LA.GpuLease(str(tmp_path / "gpu.lock"), status_fn=status(7200), procs_fn=lambda: [])
    rep = RA.run_cycle(reg, LA.OllamaBackend(f.url, MODEL), str(tmp_path / "out"), lease=lease)
    assert rep["device"]["device"] == "cuda" and rep["device"]["released_utc"]
    assert rep["unload"] == {"requested": True, "ok": True, "still_loaded": []} and f.loaded == set()
    chats = [r[2] for r in f.requests if r[1] == "/api/chat"]
    assert len(chats) == 3 and all("num_gpu" not in c["options"] for c in chats)
    v = reg.view()
    m = v.manifests[v.proposals[rep["recorded"][0]["proposal_id"]]["manifest_sha"]]
    assert m["runtime"]["backend"] == "ollama" and m["runtime"]["endpoint"] == "loopback"
    assert m["model"]["model_digest"] == "d" * 64 and m["quantization"] == "Q4_K_M" and m["device"]["used"] == "cuda"
    assert reg.population()["registered_experiments"] == 2 and reg.verify()["ok"]
    busy = LA.GpuLease(str(tmp_path / "gpu.lock"), status_fn=status(3000), procs_fn=lambda: [])
    n0 = len(f.requests)
    rep2 = RA.run_cycle(reg, LA.OllamaBackend(f.url, MODEL), str(tmp_path / "out2"), lease=busy)
    assert rep2["device"]["device"] == "cpu"                       # VRAM short: the model runs on the CPU instead
    chats2 = [r[2] for r in f.requests[n0:] if r[1] == "/api/chat"]
    assert len(chats2) == 3 and all(c["options"].get("num_gpu") == 0 for c in chats2)
