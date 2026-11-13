"""Local language-model adapter for the research assistant. Research only: no orders, no keys, no market data.

**Local only.** The one real backend talks to an Ollama runtime over HTTP on the loopback interface
(``127.0.0.1`` / ``::1``). Any other address is refused before a connection is attempted, and environment proxies are
ignored, so a request can never leave the machine. There is no remote or hosted backend, and nothing falls back to
one: if the runtime is not there, the caller gets ``RuntimeUnavailable``.

**Backends.**

- ``OllamaBackend``: availability (``/api/version``, ``/api/tags``), model identity and quantisation
  (``/api/show``), structured JSON chat (``/api/chat`` with a JSON-schema ``format``), loaded models and their VRAM
  (``/api/ps``) and explicit unloading (``keep_alive: 0``).
- ``MockBackend``: deterministic and offline; it answers through a responder function and always identifies itself as
  a mock, so its output can never pass for a real model's.

**The client** (``LocalAIClient``) bounds every call: input and output size limits, a per-request timeout, a retry
limit, JSON parsing and a caller-supplied validator (invalid output is retried, then refused), a CPU retry after a
CUDA out-of-memory error when allowed, and an explicit ``unload``. Errors are logged with credential-looking text
removed. The model's text is data: nothing here executes it.

**GPU coordination** (``GpuLease``): one GPU user at a time through a cross-process lock file; checks free VRAM
(``nvidia-smi``) against the declared need plus a reserve; treats another Python process holding a CUDA context (for
example the nightly exploration's XGBoost training) as a GPU job in progress; picks ``cuda`` or, when allowed, ``cpu``;
records the device actually used and the VRAM before and after; and enforces a time budget.

**What actually ran** (recorded per request): ``OllamaBackend.placement`` reads ``/api/ps`` after each generation, so
the provenance says where the weights really were (all on the GPU, all on the CPU, or split) and the context the
runtime allocated, not just what was asked for. ``identify`` refuses a remote ("cloud") model and records whether the
local build's digest is the one verified below. The client refuses output when the prompt filled the context window
(the runtime may have cut the input) or the reply was cut off at the token limit.

The model checked for this adapter (13 Nov 2026, from https://ollama.com/library/qwen3.5:4b, its registry manifest and
https://huggingface.co/Qwen/Qwen3.5-4B): ``qwen3.5:4b``, Qwen3.5-4B post-trained, 4.21B parameters, Apache-2.0,
thinking on by default (turned off here with ``think: false``). The tag has two builds; Ollama runs the llama.cpp
(GGUF) build ``d8b0f5e9760c`` on an NVIDIA GPU: Q4_K_M weights (2.6 GB) plus a BF16 vision projector (676 MB), 3.3 GB
in all. The tag's other build (MLX, ``7f3251fa6878``, 4.0 GB) is not used here.
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

from core.research_engine.jobs import instance_lock, iso, sha256_bytes, utcnow  # noqa: E402

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3.5:4b"
DEFAULT_GPU_LOCK = os.path.join(APP, "state", "gpu", "gpu.lock")
LLM_VRAM_NEED_MIB = 4800            # measured 13 Nov 2026 (qwen3.5:4b, Ollama 0.40.16): 4,559 MiB above idle at the
                                    # assistant's 24,576-token context (4,279 at 16,384), plus a margin
VRAM_RESERVE_MIB = 1024             # left for the desktop and other applications
VERIFIED_MODELS = {
    "qwen3.5:4b": {"source": "https://ollama.com/library/qwen3.5:4b",
                   "weights": "https://huggingface.co/Qwen/Qwen3.5-4B",
                   "publisher": "Qwen team (Alibaba)", "licence": "Apache-2.0", "quantization": "Q4_K_M",
                   "parameters": "4.21B", "engine": "llama.cpp (GGUF)", "manifest_digest": "d8b0f5e9760c",
                   "layers": {"model": "sha256:a9d0a3e1d8c9 (Q4_K_M, 2,648,593,216 bytes)",
                              "projector": "sha256:e56a899b1540 (BF16, 675,569,120 bytes)",
                              "license": "sha256:50cbab8a892c", "params": "sha256:9371364b27a5"},
                   "download_gb": 3.3, "other_build_not_used": "MLX 7f3251fa6878 (4.0 GB)",
                   "thinking_default": "on (disabled per request with think=false)", "checked": "2026-11-13"},
}
MIN_LOCAL_MODEL_BYTES = 100_000_000   # a remote ("cloud") entry is a stub of a few hundred bytes, never weights


class LocalAIError(RuntimeError):
    """A refused or failed local inference. The message never contains credentials."""


class NotLocal(LocalAIError):
    """The runtime address is not a loopback address."""


class RuntimeUnavailable(LocalAIError):
    """No local runtime is reachable (nothing is substituted for it)."""


class InferenceTimeout(LocalAIError):
    pass


class OutOfMemory(LocalAIError):
    pass


class InvalidOutput(LocalAIError):
    def __init__(self, errors: List[str], raw: str = "", attempts: Optional[List[Dict[str, Any]]] = None):
        self.errors, self.raw, self.attempts = list(errors), raw, list(attempts or [])
        super().__init__("model output refused: " + "; ".join(self.errors[:5]))


class GpuBusy(LocalAIError):
    pass


# ---------------------------------------------------------------------------------------------- hygiene
_SECRETISH = re.compile(r"(?i)(api[_-]?key|token|secret|password|authorization|bearer)\s*[:=]?\s*"
                        r"(?:(?:bearer|basic)\s+)?\S+")


def scrub(text: Any) -> str:
    """Remove credential-looking text and the values of credential-like environment variables."""
    s = str(text)
    for k, val in os.environ.items():
        if val and len(val) >= 8 and re.search(r"(?i)key|secret|token|password", k):
            s = s.replace(val, "[removed]")
    return _SECRETISH.sub(lambda m: m.group(1) + "=[removed]", s)[:500]


def loopback_url(url: str) -> str:
    """The runtime URL, only if it is plain http on a loopback address; refused otherwise (no connection made)."""
    u = urllib.parse.urlsplit(str(url))
    host = u.hostname or ""
    if u.scheme != "http" or u.username or u.password or u.query or u.fragment or u.path not in ("", "/"):
        raise NotLocal(f"only a plain http://127.0.0.1:<port> runtime address is accepted, not {scrub(url)!r}")
    if host == "localhost":
        host = "127.0.0.1"
    try:
        ok = ipaddress.ip_address(host).is_loopback
    except ValueError:
        ok = False
    if not ok:
        raise NotLocal(f"the local AI runtime must be on the loopback interface, not {host!r}")
    port = u.port or 11434
    return f"http://{'[' + host + ']' if ':' in host else host}:{port}"


# ---------------------------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class GenerationParams:
    temperature: float = 0.2
    max_tokens: int = 1500
    seed: int = 7
    num_ctx: int = 16384
    timeout_s: float = 180.0
    retries: int = 1
    device: str = "cuda"                # "cuda" (offload to the GPU) or "cpu" (num_gpu = 0)
    think: bool = False

    def options(self) -> Dict[str, Any]:
        o = {"temperature": float(self.temperature), "num_predict": int(self.max_tokens), "seed": int(self.seed),
             "num_ctx": int(self.num_ctx)}
        if self.device == "cpu":
            o["num_gpu"] = 0
        return o

    def check(self) -> None:
        if not (0.0 <= self.temperature <= 1.5) or not (16 <= self.max_tokens <= 8192) \
                or not (512 <= self.num_ctx <= 65536) or not (1 <= self.timeout_s <= 1800) \
                or not (0 <= self.retries <= 3) or self.device not in ("cuda", "cpu"):
            raise LocalAIError("generation parameters are outside their allowed limits")


# ---------------------------------------------------------------------------------------------- backends
class OllamaBackend:
    name = "ollama"

    def __init__(self, url: str = DEFAULT_URL, model: str = DEFAULT_MODEL, connect_timeout: float = 5.0):
        self.url = loopback_url(url)
        self.model = str(model)
        self.connect_timeout = connect_timeout
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never an environment proxy

    def _call(self, path: str, body: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.url + path, data=data, method="GET" if body is None else "POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with self._opener.open(req, timeout=timeout or self.connect_timeout) as r:
                return json.loads(r.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as e:
            text = e.read().decode("utf-8", "replace")
            if re.search(r"(?i)out of memory|cudaMalloc|CUDA error|insufficient memory", text):
                raise OutOfMemory(f"runtime reported out of memory: {scrub(text)}")
            raise LocalAIError(f"runtime error {e.code} on {path}: {scrub(text)}")
        except urllib.error.URLError as e:
            if "timed out" in str(e.reason):
                raise InferenceTimeout(f"{path} timed out")
            raise RuntimeUnavailable(f"no local AI runtime at {self.url} ({scrub(e.reason)})")
        except (TimeoutError, OSError) as e:
            if "timed out" in str(e):
                raise InferenceTimeout(f"{path} timed out")
            raise RuntimeUnavailable(f"no local AI runtime at {self.url} ({scrub(e)})")
        except ValueError:
            raise LocalAIError(f"the runtime returned invalid JSON on {path}")

    def available(self) -> Dict[str, Any]:
        try:
            version = self._call("/api/version").get("version")
            tags = self._call("/api/tags").get("models") or []
        except RuntimeUnavailable as e:
            return {"reachable": False, "url": self.url, "reason": str(e), "model": self.model}
        names = [t.get("name") or t.get("model") for t in tags]
        return {"reachable": True, "url": self.url, "runtime_version": version, "models": names,
                "model": self.model, "model_present": self.model in names}

    def identify(self) -> Dict[str, Any]:
        tags = self._call("/api/tags").get("models") or []
        tag = next((t for t in tags if (t.get("name") or t.get("model")) == self.model), None)
        if tag is None:
            raise RuntimeUnavailable(f"model {self.model} is not present in the local runtime (not downloaded)")
        show = self._call("/api/show", {"model": self.model})
        remote = [k for k in ("remote_host", "remote_model") if show.get(k) or tag.get(k)]
        if remote or int(tag.get("size") or 0) < MIN_LOCAL_MODEL_BYTES:
            raise NotLocal(f"model {self.model} is not local weights on this machine ({remote or 'no weights'}): a "
                           "remote model is never used")
        det = show.get("details") or tag.get("details") or {}
        lic = show.get("license") or ""
        info = show.get("model_info") or {}
        arch = info.get("general.architecture")
        verified = VERIFIED_MODELS.get(self.model)
        digest = str(tag.get("digest") or "")
        return {"backend": "ollama", "runtime": "ollama", "runtime_version": self._call("/api/version").get("version"),
                "model": self.model, "model_digest": tag.get("digest"), "size_bytes": tag.get("size"),
                "family": det.get("family"), "parameters": det.get("parameter_size"),
                "quantization": det.get("quantization_level"), "format": det.get("format"),
                "architecture": arch, "trained_context": info.get(f"{arch}.context_length") if arch else None,
                "capabilities": show.get("capabilities"), "default_parameters": show.get("parameters"),
                "local_weights": True,
                "digest_matches_verified": bool(verified) and digest.startswith(verified["manifest_digest"]),
                "licence_sha256": sha256_bytes(lic.encode("utf-8")) if lic else None,
                "licence_first_line": lic.strip().splitlines()[0][:80] if lic.strip() else None,
                "verified_reference": verified}

    def chat(self, system: str, user: str, schema: Dict[str, Any], params: GenerationParams) -> Dict[str, Any]:
        body = {"model": self.model, "stream": False, "format": schema, "think": bool(params.think),
                "keep_alive": "10m", "options": params.options(),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        r = self._call("/api/chat", body, timeout=params.timeout_s)
        msg = r.get("message") or {}
        ev, dur = r.get("eval_count") or 0, r.get("eval_duration") or 0
        pe, pdur = r.get("prompt_eval_count") or 0, r.get("prompt_eval_duration") or 0
        return {"content": msg.get("content") or "",
                "stats": {"prompt_tokens": r.get("prompt_eval_count"), "output_tokens": ev,
                          "total_s": round((r.get("total_duration") or 0) / 1e9, 3),
                          "load_s": round((r.get("load_duration") or 0) / 1e9, 3),
                          "prompt_s": round(pdur / 1e9, 3), "generate_s": round(dur / 1e9, 3),
                          "prompt_tokens_per_s": round(pe / (pdur / 1e9), 1) if pdur else None,
                          "tokens_per_s": round(ev / (dur / 1e9), 2) if dur else None,
                          "done_reason": r.get("done_reason")}}

    def loaded(self) -> List[Dict[str, Any]]:
        return [{"model": m.get("name") or m.get("model"), "size": m.get("size"), "size_vram": m.get("size_vram"),
                 "context_length": m.get("context_length")}
                for m in (self._call("/api/ps").get("models") or [])]

    def placement(self) -> Optional[Dict[str, Any]]:
        """Where the runtime really holds the model now (``/api/ps``): all on the GPU, all on the CPU, or split."""
        for m in self.loaded():
            if m["model"] == self.model:
                return describe_placement(m.get("size"), m.get("size_vram"), m.get("context_length"))
        return None

    def unload(self, wait_s: float = 15.0) -> bool:
        """Ask the runtime to drop the model now (keep_alive 0) and wait until it is no longer loaded."""
        self._call("/api/generate", {"model": self.model, "keep_alive": 0}, timeout=30)
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if not any(m["model"] == self.model for m in self.loaded()):
                return True
            time.sleep(0.25)
        return False


class MockBackend:
    """Deterministic offline stand-in. ``responder(task, system, user, schema) -> str`` produces the text."""
    name = "mock"

    def __init__(self, responder: Callable[[str, str, str, Dict[str, Any]], str], delay_s: float = 0.0,
                 failures: Optional[List[Exception]] = None):
        self.responder, self.delay_s = responder, delay_s
        self.failures = list(failures or [])
        self.calls: List[Dict[str, Any]] = []
        self.is_loaded = False
        self.task = ""

    def available(self) -> Dict[str, Any]:
        return {"reachable": True, "url": "mock (no network)", "runtime_version": "mock", "models": ["mock"],
                "model": "mock", "model_present": True}

    def identify(self) -> Dict[str, Any]:
        code = getattr(self.responder, "__qualname__", "responder")
        return {"backend": "mock", "runtime": "mock", "runtime_version": "mock", "model": "mock-deterministic",
                "model_digest": sha256_bytes(f"mock:{code}".encode()), "family": "mock", "parameters": "0",
                "quantization": "none (mock)", "format": "none", "licence_sha256": None,
                "licence_first_line": None, "verified_reference": None}

    def chat(self, system: str, user: str, schema: Dict[str, Any], params: GenerationParams) -> Dict[str, Any]:
        self.calls.append({"task": self.task, "params": asdict(params)})
        self.is_loaded = True
        if self.failures:
            raise self.failures.pop(0)
        if self.delay_s:
            if self.delay_s >= params.timeout_s:
                time.sleep(min(params.timeout_s, 2.0))
                raise InferenceTimeout("mock request timed out")
            time.sleep(self.delay_s)
        text = self.responder(self.task, system, user, schema)
        return {"content": text, "stats": {"prompt_tokens": len(system + user) // 4, "output_tokens": len(text) // 4,
                                           "total_s": self.delay_s, "load_s": 0.0, "tokens_per_s": None,
                                           "estimated": True}}

    def loaded(self) -> List[Dict[str, Any]]:
        return [{"model": "mock-deterministic", "size": 0, "size_vram": 0}] if self.is_loaded else []

    def placement(self) -> Optional[Dict[str, Any]]:
        return {"where": "none (mock)", "gpu_fraction": 0.0, "size_bytes": 0, "size_vram_bytes": 0,
                "context_length": None}

    def unload(self, wait_s: float = 0.0) -> bool:
        self.is_loaded = False
        return True


# ---------------------------------------------------------------------------------------------- GPU coordination
def describe_placement(size: Any, size_vram: Any, context_length: Any = None) -> Dict[str, Any]:
    """``gpu`` when every byte of the loaded model is in VRAM, ``cpu`` when none is, ``split`` otherwise."""
    size, vram = int(size or 0), int(size_vram or 0)
    where = "unknown" if size <= 0 else "gpu" if vram >= size else "cpu" if vram <= 0 else "split"
    return {"where": where, "gpu_fraction": round(min(vram / size, 1.0), 4) if size > 0 else 0.0,
            "size_bytes": size, "size_vram_bytes": vram, "context_length": context_length}


DEVICE_OF_PLACEMENT = {"gpu": "cuda", "cpu": "cpu", "split": "split (GPU and CPU)"}


def _smi(args: List[str], run=subprocess.run) -> Optional[str]:
    try:
        r = run(["nvidia-smi"] + args, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def gpu_status(run=subprocess.run) -> Optional[Dict[str, Any]]:
    out = _smi(["--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
                "--format=csv,noheader,nounits"], run)
    if not out or not out.strip():
        return None
    parts = [x.strip() for x in out.strip().splitlines()[0].split(",")]
    try:
        return {"name": parts[0], "total_mib": int(float(parts[1])), "used_mib": int(float(parts[2])),
                "free_mib": int(float(parts[3])), "driver": parts[4]}
    except (IndexError, ValueError):
        return None


def compute_processes(run=subprocess.run) -> List[Dict[str, Any]]:
    out = _smi(["--query-compute-apps=pid,process_name", "--format=csv,noheader"], run) or ""
    procs = []
    for line in out.splitlines():
        bits = [x.strip() for x in line.split(",", 1)]
        if len(bits) == 2 and bits[0].isdigit():
            procs.append({"pid": int(bits[0]), "name": bits[1]})
    return procs


class GpuLease:
    """Exclusive, budgeted use of the GPU for one bounded job. ``device`` says what was actually granted."""

    def __init__(self, lock_path: str = DEFAULT_GPU_LOCK, need_mib: int = LLM_VRAM_NEED_MIB,
                 reserve_mib: int = VRAM_RESERVE_MIB, time_budget_s: float = 1800.0, allow_cpu: bool = True,
                 lock_wait_s: float = 2.0, status_fn=gpu_status, procs_fn=compute_processes):
        self.lock_path, self.need, self.reserve = lock_path, int(need_mib), int(reserve_mib)
        self.time_budget_s, self.allow_cpu, self.lock_wait_s = float(time_budget_s), allow_cpu, lock_wait_s
        self.status_fn, self.procs_fn = status_fn, procs_fn
        self.record: Dict[str, Any] = {}
        self._lock = None
        self._deadline = 0.0

    def __enter__(self) -> "GpuLease":
        lock = instance_lock(self.lock_path)
        end = time.monotonic() + self.lock_wait_s
        while not lock.acquire():
            if time.monotonic() >= end:
                raise GpuBusy(f"another GPU job holds {self.lock_path}")
            time.sleep(0.05)
        self._lock = lock
        try:
            self._decide()
        except BaseException:
            lock.release()
            self._lock = None
            raise
        self._deadline = time.monotonic() + self.time_budget_s
        return self

    def _decide(self) -> None:
        st = self.status_fn()
        others = [p for p in self.procs_fn() if p["pid"] != os.getpid()
                  and re.search(r"(?i)python[w]?(\.exe)?$", p["name"])]
        rec = {"acquired_utc": iso(utcnow()), "lock": self.lock_path, "need_mib": self.need,
               "reserve_mib": self.reserve, "gpu": st, "other_cuda_python_processes": others,
               "time_budget_s": self.time_budget_s}
        if st is None:
            reason = "no NVIDIA GPU or nvidia-smi found"
        elif others:
            reason = f"another Python process holds a CUDA context ({others[0]['pid']}): a GPU job is running"
        elif st["free_mib"] - self.reserve < self.need:
            reason = f"free VRAM {st['free_mib']} MiB minus reserve {self.reserve} is below the need {self.need}"
        else:
            reason = ""
        if not reason:
            rec.update(device="cuda", reason="enough free VRAM and no other GPU job")
        elif self.allow_cpu:
            rec.update(device="cpu", reason="CPU instead of the GPU: " + reason)
        else:
            raise GpuBusy(reason)
        self.record = rec

    @property
    def device(self) -> str:
        return self.record.get("device", "cpu")

    def remaining_s(self) -> float:
        return self._deadline - time.monotonic()

    def check_time(self) -> None:
        if self.remaining_s() <= 0:
            raise InferenceTimeout(f"the GPU lease's time budget of {self.time_budget_s}s is spent")

    def __exit__(self, *exc) -> None:
        st = self.status_fn()
        self.record.update(released_utc=iso(utcnow()), gpu_after=st)
        if self._lock is not None:
            self._lock.release()
            self._lock = None


class NoLease:
    """For the mock backend: no GPU, nothing to lock."""
    def __init__(self, time_budget_s: float = 1800.0):
        self.time_budget_s = time_budget_s
        self.record = {"device": "none (mock backend)", "reason": "mock backend uses no GPU"}
        self._deadline = 0.0

    def __enter__(self):
        self._deadline = time.monotonic() + self.time_budget_s
        return self

    @property
    def device(self) -> str:
        return "cpu"

    def remaining_s(self) -> float:
        return self._deadline - time.monotonic()

    def check_time(self) -> None:
        if self.remaining_s() <= 0:
            raise InferenceTimeout(f"the cycle's time budget of {self.time_budget_s}s is spent")

    def __exit__(self, *exc):
        self.record["released_utc"] = iso(utcnow())


# ---------------------------------------------------------------------------------------------- the client
_THINK = re.compile(r"<think>.*?</think>", re.S)


class LocalAIClient:
    def __init__(self, backend, params: GenerationParams = GenerationParams(), max_input_chars: int = 120_000,
                 max_output_chars: int = 40_000, allow_cpu_fallback: bool = True,
                 log: Optional[Callable[[Dict[str, Any]], None]] = None):
        params.check()
        self.backend, self.params = backend, params
        self.max_input_chars, self.max_output_chars = max_input_chars, max_output_chars
        self.allow_cpu_fallback = allow_cpu_fallback
        self.log = log or (lambda rec: None)
        self.devices_used: List[str] = []

    def generate_json(self, task: str, system: str, user: str, schema: Dict[str, Any],
                      validate: Callable[[Any], List[str]], params: Optional[GenerationParams] = None,
                      deadline: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
        """One structured generation: bounded, validated, retried at most ``retries`` times, else refused."""
        p = params or self.params
        p.check()
        if len(system) + len(user) > self.max_input_chars:
            raise LocalAIError(f"input of {len(system) + len(user)} characters exceeds {self.max_input_chars}")
        attempts: List[Dict[str, Any]] = []
        errors: List[str] = []
        raw = ""
        if hasattr(self.backend, "task"):
            self.backend.task = task
        for n in range(1 + p.retries):
            if deadline:
                deadline()
            t0 = time.monotonic()
            pa = replace(p, seed=p.seed + n)            # the same seed would only repeat the same output
            try:
                r = self.backend.chat(system, user, schema, pa)
            except InferenceTimeout as e:
                attempts.append({"attempt": n + 1, "device": pa.device, "seed": pa.seed, "error": "timeout"})
                self.log({"task": task, "attempt": n + 1, "error": scrub(e)})
                errors = [str(e)]
                continue
            except OutOfMemory as e:
                attempts.append({"attempt": n + 1, "device": pa.device, "seed": pa.seed, "error": "out of memory"})
                self.log({"task": task, "attempt": n + 1, "error": scrub(e)})
                if p.device == "cuda" and self.allow_cpu_fallback:
                    p = replace(p, device="cpu")
                    errors = [str(e)]
                    continue
                raise
            placement = self._placement()
            used = DEVICE_OF_PLACEMENT.get((placement or {}).get("where"), pa.device)
            self.devices_used.append(used)
            raw = str(r.get("content") or "")
            stats = r.get("stats") or {}
            rec = {"attempt": n + 1, "device": used, "requested_device": pa.device, "seed": pa.seed,
                   "placement": placement, "seconds": round(time.monotonic() - t0, 3), "stats": stats,
                   "raw_sha256": sha256_bytes(raw.encode("utf-8"))}
            fatal = self._limit_errors(stats, pa)
            errors = fatal or self._parse_errors(raw)
            obj = None
            if not errors:
                obj = json.loads(_THINK.sub("", raw).strip())
                errors = list(validate(obj) or [])
            rec["errors"] = errors[:10]
            attempts.append(rec)
            if not errors:
                return {"output": obj, "raw": raw, "attempts": attempts, "device": used, "placement": placement,
                        "params": asdict(pa)}
            self.log({"task": task, "attempt": n + 1, "error": scrub("; ".join(errors[:3]))})
            if fatal:
                break                                     # the same request would hit the same limit again
        if attempts and all(a.get("error") == "timeout" for a in attempts):
            raise InferenceTimeout(f"all {len(attempts)} attempt(s) timed out after {p.timeout_s}s each")
        raise InvalidOutput(errors or ["no valid output"], raw, attempts)

    def _placement(self) -> Optional[Dict[str, Any]]:
        fn = getattr(self.backend, "placement", None)
        try:
            return fn() if fn else None
        except LocalAIError:
            return None

    @staticmethod
    def _limit_errors(stats: Dict[str, Any], p: GenerationParams) -> List[str]:
        """Refuse output the runtime produced from a possibly cut prompt, or cut off at the token limit. (The runtime
        silently drops the start of a prompt longer than its context window; measured on Ollama 0.40.16.)"""
        if stats.get("estimated"):
            return []                                     # the mock's counts are estimates, not runtime facts
        pt, ot = stats.get("prompt_tokens"), stats.get("output_tokens") or 0
        if isinstance(pt, int) and pt + int(ot) >= p.num_ctx:
            return [f"the prompt ({pt} tokens) and reply filled the {p.num_ctx}-token context window, so the runtime "
                    "may have cut the input: output refused"]
        if stats.get("done_reason") == "length":
            return [f"the reply was cut off at the {p.max_tokens}-token limit: output refused"]
        return []

    def _parse_errors(self, raw: str) -> List[str]:
        if len(raw) > self.max_output_chars:
            return [f"output of {len(raw)} characters exceeds {self.max_output_chars}"]
        text = _THINK.sub("", raw).strip()
        try:
            obj = json.loads(text)
        except ValueError:
            return ["output is not valid JSON"]
        if not isinstance(obj, dict):
            return ["output must be a JSON object"]
        return []

    def unload(self) -> bool:
        return bool(self.backend.unload())
