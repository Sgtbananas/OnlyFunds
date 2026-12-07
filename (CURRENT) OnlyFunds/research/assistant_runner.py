"""G2: one bounded, repeatable local-model cycle on a registry COPY (RESEARCH ONLY; advisory; nothing is registered).

    python research/assistant_runner.py run --source REGISTRY --work NEW_DIR --ollama PATH\\ollama.exe
                                            [--gpu-lock FILE] [--ready-timeout 90] [--time-budget 900]

What one run does, in order, and what makes it stop:
 1. Refuses inside the quiet window (11:15-12:45 Sydney), when ``--work`` exists, or when ``--work`` is or lies
    inside the production registry.
 2. Refuses if any Ollama process or any listener on 127.0.0.1:11434 already exists. It never stops, reuses or
    waits for one.
 3. Copies ``--source`` (read-only) to ``NEW_DIR/registry_copy`` and requires the copy to be byte-identical.
 4. Starts its own ``ollama serve`` (loopback, no cloud, one model, one request, no pruning) and waits for
    ``/api/version``.
 5. Requires the pinned model build (digest ``d8b0f5e9760c``).
 6. Runs one assistant cycle on the copy with ``--no-cpu`` (a child process of this runner).
 7. Requires every generation to have been placed on the GPU in full (``gpu``, fraction 1.0).
 8. Requires the model to be unloaded (``/api/ps`` empty).
 9. Always, also after a failure: stops the server process it started (and only that process tree), then
    requires no Ollama process, no listener, and VRAM back at the level measured before the start.
10. Requires ``--source`` to be byte-identical to what it was, and writes ``NEW_DIR/runner_record.json``.

The model's output is not judged here and is not quality evidence. The deterministic replay of saved outputs
through the validators is. Exit codes: 0 every check passed, 2 a check failed (see the record), 15 refused
before anything was started.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import gpu_lease as GL  # noqa: E402

HOST, PORT = "127.0.0.1", 11434
URL = f"http://{HOST}:{PORT}"
MODEL, DIGEST = "qwen3.5:4b", "d8b0f5e9760c"
PRODUCTION_REGISTRY = os.path.join(APP, "state", "research_registry")
SERVER_ENV = {"OLLAMA_HOST": f"{HOST}:{PORT}", "OLLAMA_NO_CLOUD": "1", "OLLAMA_MAX_LOADED_MODELS": "1",
              "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_NOPRUNE": "1"}
VRAM_IDLE_TOLERANCE_MIB = 200       # desktop applications move the idle level by tens of MiB between readings
EXIT_OK, EXIT_FAILED, EXIT_REFUSED = 0, 2, 15


class Refused(RuntimeError):
    """Nothing was started."""


class CheckFailed(RuntimeError):
    """A required check failed after the run had started; the runner still cleans up."""


def _norm(path: str) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


def inside(path: str, folder: str) -> bool:
    """``path`` is ``folder`` or lies in it, under any spelling (relative, .., case, trailing separator, links)."""
    p, f = _norm(path), _norm(folder)
    return p == f or p.startswith(f.rstrip("\\/") + os.sep)


def tree_sha256(root: str) -> Dict[str, Any]:
    """Every file under ``root`` (relative path, size, SHA-256) and one hash over all of them. Lock files are
    listed by name only: an open lock cannot always be read and holds no data."""
    files = {}
    for d, _, names in os.walk(root):
        for n in sorted(names):
            full = os.path.join(d, n)
            rel = os.path.relpath(full, root).replace("\\", "/")
            if n.endswith(".lock"):
                files[rel] = "lock"
                continue
            h = hashlib.sha256()
            with open(full, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            files[rel] = h.hexdigest()
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()
    return {"files": len(files), "sha256": digest, "by_file": files}


class Host:
    """Everything the runner asks of the machine. Tests replace it; nothing else touches processes or the network."""

    def now(self):
        return None                                   # None: the lease module reads the clock

    def ollama_processes(self) -> List[Dict[str, Any]]:
        if os.name == "nt":
            r = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=30)
            rows = [x.strip('"').split('","') for x in r.stdout.splitlines() if x.strip()]
            return [{"name": x[0], "pid": int(x[1])} for x in rows
                    if len(x) > 1 and x[0].lower().startswith("ollama") and x[1].isdigit()]
        r = subprocess.run(["ps", "-eo", "pid=,comm="], capture_output=True, text=True, timeout=30)
        rows = [x.split(None, 1) for x in r.stdout.splitlines() if x.strip()]
        return [{"name": x[1], "pid": int(x[0])} for x in rows
                if len(x) == 2 and os.path.basename(x[1]).lower().startswith("ollama")]

    def listening(self) -> bool:
        try:
            with socket.create_connection((HOST, PORT), timeout=1.0):
                return True
        except OSError:
            return False

    def gpu(self) -> Optional[Dict[str, Any]]:
        return GL.gpu_status()

    def get(self, path: str, timeout: float = 5.0) -> Any:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never an environment proxy
        with opener.open(URL + path, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8") or "{}")

    def start_server(self, exe: str, log_path: str):
        env = dict(os.environ, **SERVER_ENV)
        log = open(log_path, "ab")
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        return subprocess.Popen([exe, "serve"], env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, creationflags=flags), log

    def stop_server(self, proc) -> None:
        """Stop the process this runner started, with its children. No other process is ever addressed."""
        if proc.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, text=True,
                               timeout=30)
            else:
                proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=20)

    def run_cycle(self, argv: List[str], log_path: str, timeout: float) -> int:
        with open(log_path, "ab") as log:
            return subprocess.run([sys.executable, "-B", os.path.join(HERE, "research_assistant.py")] + argv,
                                  stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  timeout=timeout).returncode

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def clock(self) -> float:
        return time.monotonic()


def _wait(host: Host, condition, timeout: float, step: float = 0.5):
    end = host.clock() + timeout
    while True:
        value = condition()
        if value:
            return value
        if host.clock() >= end:
            return value
        host.sleep(step)


def _write_once(path: str, doc: Dict[str, Any]) -> None:
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")


def run(source: str, work: str, ollama_exe: str, gpu_lock: Optional[str] = None, ready_timeout: float = 90.0,
        time_budget: float = 900.0, host: Optional[Host] = None) -> Dict[str, Any]:
    """One bounded run. Returns the record (also written to ``work/runner_record.json`` once the run has started).
    Raises ``Refused`` when nothing was started."""
    host = host or Host()
    window = GL.quiet_window_reason(host.now())
    if window:
        raise Refused(window)
    if not os.path.isdir(source):
        raise Refused(f"the source registry {source} is not a folder")
    if os.path.exists(work):
        raise Refused(f"{work} already exists: every run gets a new folder and a fresh copy")
    if inside(work, PRODUCTION_REGISTRY) or inside(work, source):
        raise Refused("the work folder may not be, or lie inside, the production registry or the source")
    if not os.path.isfile(ollama_exe):
        raise Refused(f"no runtime executable at {ollama_exe}")
    existing, listener = host.ollama_processes(), host.listening()
    if existing or listener:
        raise Refused(f"an Ollama instance already exists (processes {existing}, listener on {PORT}: {listener}); "
                      "this runner never stops or reuses one")
    gpu_before = host.gpu()
    if gpu_before is None:
        raise Refused("no NVIDIA GPU or nvidia-smi found")

    os.makedirs(work)
    copy = os.path.join(work, "registry_copy")
    gpu_lock = gpu_lock or os.path.join(work, "gpu.lock")
    rec: Dict[str, Any] = {"kind": "assistant_bounded_run", "source": os.path.abspath(source), "work": os.path.abspath(
        work), "model": MODEL, "required_digest": DIGEST, "server_env": SERVER_ENV, "gpu_before": gpu_before,
        "checks": {}, "problems": [], "label": "RUNTIME CHECK ONLY: the model's output is not quality evidence"}
    checks, problems = rec["checks"], rec["problems"]

    def need(name: str, ok: bool, detail: Any = None) -> None:
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            problems.append(name)
            raise CheckFailed(name)

    proc = log = None
    try:
        before = tree_sha256(source)
        shutil.copytree(source, copy)
        copied, after_copy = tree_sha256(copy), tree_sha256(source)
        rec["source_tree"] = {"files": before["files"], "sha256": before["sha256"]}
        need("copy_is_byte_identical", copied["by_file"] == before["by_file"] == after_copy["by_file"],
             {"copy_sha256": copied["sha256"], "source_sha256": before["sha256"]})
        if inside(copy, PRODUCTION_REGISTRY):
            need("copy_is_not_the_production_registry", False)
        proc, log = host.start_server(ollama_exe, os.path.join(work, "ollama_serve.log"))
        rec["server_pid"] = proc.pid
        version = _wait(host, lambda: _try(lambda: host.get("/api/version").get("version")), ready_timeout)
        need("runtime_ready", bool(version), {"version": version, "timeout_s": ready_timeout})
        tags = host.get("/api/tags").get("models") or []
        tag = next((t for t in tags if (t.get("name") or t.get("model")) == MODEL), None)
        digest = str((tag or {}).get("digest") or "")
        need("model_digest", digest.startswith(DIGEST), {"found": digest[:12] or None, "required": DIGEST})
        need("nothing_loaded_before_the_cycle", not (host.get("/api/ps").get("models") or []))
        out = os.path.join(work, "cycle")
        code = host.run_cycle(["--url", URL, "--model", MODEL, "--gpu-lock", gpu_lock, "cycle", "--root", copy,
                               "--out", out, "--no-cpu", "--time-budget", str(time_budget)],
                              os.path.join(work, "cycle.log"), time_budget + 120)
        need("cycle_exit_code", code == 0, {"exit_code": code})
        reports = sorted(f for f in (os.listdir(out) if os.path.isdir(out) else []) if f.startswith("assistant_cycle_"))
        need("one_cycle_report", len(reports) == 1, reports)
        report = json.load(open(os.path.join(out, reports[0]), encoding="utf-8"))
        gen = report.get("generation") or {}
        placements = {t: (g or {}).get("placement") for t, g in gen.items()}
        rec["cycle"] = {"report": reports[0], "cycle_id": report.get("cycle_id"), "lease": report.get("device"),
                        "placements": placements, "unload": report.get("unload"),
                        "outcomes": {t: [r.get("outcome") for r in rows]
                                     for t, rows in (report.get("decisions") or {}).items()},
                        "raw_sha256": {t: [a.get("raw_sha256") for a in ((g or {}).get("attempts") or [])]
                                       for t, g in gen.items()},
                        "attempt_devices": {t: [a.get("device") for a in ((g or {}).get("attempts") or [])]
                                            for t, g in gen.items()}}
        need("lease_granted_cuda", (report.get("device") or {}).get("device") == "cuda", report.get("device"))
        need("every_task_generated", set(gen) == {"hypothesis", "review", "recommendation"}, sorted(gen))
        need("placement_gpu_in_full", bool(placements) and all(
            isinstance(p, dict) and p.get("where") == "gpu" and p.get("gpu_fraction") == 1.0
            for p in placements.values()), placements)
        need("every_attempt_on_cuda", all(d == "cuda" for ds in rec["cycle"]["attempt_devices"].values() for d in ds),
             rec["cycle"]["attempt_devices"])
        loaded = _wait(host, lambda: not (host.get("/api/ps").get("models") or []), 20.0)
        need("model_unloaded", bool(loaded), _try(lambda: host.get("/api/ps")))
    except CheckFailed:
        pass
    except Exception as e:                                        # the record says what happened; cleanup still runs
        problems.append(f"error: {type(e).__name__}: {str(e)[:300]}")
    finally:
        if proc is not None:
            try:
                host.stop_server(proc)
            except Exception as e:
                problems.append(f"stopping the server failed: {type(e).__name__}: {str(e)[:200]}")
            if log is not None:
                log.close()
        gone = _wait(host, lambda: not host.ollama_processes() and not host.listening(), 30.0)
        left = host.ollama_processes()
        checks["no_ollama_process_left"] = {"ok": not left, "detail": left}
        checks["no_listener_left"] = {"ok": not host.listening(), "detail": {"port": PORT}}
        limit = gpu_before["used_mib"] + VRAM_IDLE_TOLERANCE_MIB
        gpu_after = _wait(host, lambda: _back(host.gpu(), limit), 30.0) or host.gpu()
        rec["gpu_after"] = gpu_after
        checks["vram_back_at_idle"] = {"ok": bool(gpu_after) and gpu_after["used_mib"] <= limit, "detail": {
            "before_mib": gpu_before["used_mib"], "after_mib": (gpu_after or {}).get("used_mib"),
            "tolerance_mib": VRAM_IDLE_TOLERANCE_MIB}}
        end = tree_sha256(source)
        checks["source_unchanged"] = {"ok": "source_tree" in rec and end["sha256"] == rec["source_tree"]["sha256"],
                                      "detail": {"sha256": end["sha256"]}}
        for name in ("no_ollama_process_left", "no_listener_left", "vram_back_at_idle", "source_unchanged"):
            if not checks[name]["ok"] and name not in problems:
                problems.append(name)
        rec["ok"] = not problems and bool(gone)
        _write_once(os.path.join(work, "runner_record.json"), rec)
    return rec


def _try(fn):
    try:
        return fn()
    except (urllib.error.URLError, OSError, ValueError):
        return None


def _back(gpu: Optional[Dict[str, Any]], limit: int):
    return gpu if gpu and gpu["used_mib"] <= limit else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="assistant_runner", description="One bounded local-model cycle on a registry copy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--source", required=True, help="registry to copy (read-only)")
    r.add_argument("--work", required=True, help="new folder for the copy, logs and record")
    r.add_argument("--ollama", required=True, help="path to the runtime executable")
    r.add_argument("--gpu-lock", default=None)
    r.add_argument("--ready-timeout", type=float, default=90.0)
    r.add_argument("--time-budget", type=float, default=900.0)
    a = ap.parse_args(argv)
    try:
        rec = run(a.source, a.work, a.ollama, a.gpu_lock, a.ready_timeout, a.time_budget)
    except Refused as e:
        print(json.dumps({"status": "REFUSED", "reason": str(e)}, indent=1))
        return EXIT_REFUSED
    print(json.dumps({"status": "OK" if rec["ok"] else "FAILED", "problems": rec["problems"],
                      "record": os.path.join(rec["work"], "runner_record.json"),
                      "checks": {k: v["ok"] for k, v in rec["checks"].items()}}, indent=1))
    return EXIT_OK if rec["ok"] else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
