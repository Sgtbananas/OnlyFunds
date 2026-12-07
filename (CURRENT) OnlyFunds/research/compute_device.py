"""G1: compute-device contract for new offline research training (RESEARCH ONLY; synthetic or approved data only).

A model's device is part of its result's identity: XGBoost on the CPU and on CUDA gives different probabilities
from the same data, parameters and seed. This module makes the device explicit, checks it, and records it. It
enables no CUDA path for any workload; a caller has to declare one. It changes nothing in the nightly explorer,
whose device policy is its own. torch is not imported.

**Device record** (``device_record``): a frozen, hashable ``DeviceRecord`` built from ``xgboost.build_info()``
(``USE_CUDA``, CUDA version), ``nvidia-smi`` (GPU name, driver, total memory) and the Python, numpy, xgboost and
scikit-learn versions.

**Declared device** (``declared``): ``cpu`` or ``cuda``, stated explicitly. ``auto`` is refused; ``diagnose`` says
what an automatic choice would be, for information only.

**A declared CUDA fit** (``fit_classifier``) refuses before fitting, and never falls back to the CPU, when:
- the build has no CUDA, no GPU is reported, or ``CUDA_VISIBLE_DEVICES`` hides it (``CUDA_UNAVAILABLE``);
- a tiny probe fit does not actually run on CUDA (``CUDA_UNAVAILABLE``): the argument is not proof of the device;
- no GPU lease was granted, or it was granted for the CPU (``NO_LEASE``): use ``gpu_lease.training_lease``;
- the lease's declared VRAM need is below the workload's (``NO_LEASE``);
- the job is larger than its declared workload (``WORKLOAD_TOO_LARGE``): a running fit cannot be interrupted.

**After every fit** the device is read back from the booster's saved configuration, and a difference from the
declared device is refused (``DEVICE_MISMATCH``). An XGBoost CUDA build opens a CUDA context even for a CPU fit,
so seeing the process on the GPU proves nothing; the saved configuration does.

**Identity** (``identity``): a hash of the specification, the declared device and the library versions (for CUDA
also the GPU, driver and CUDA version). CPU and CUDA results therefore never share an identity, and
``check_replay`` refuses to reproduce a result on another device or library version.

**Workloads** (``WORKLOADS``): each supported size has a row, feature, tree and depth limit and a declared VRAM
need taken from its measured peak on this host (14 November 2026 benchmark) plus a margin. The lease adds its
reserve on top. The need is an admission figure; it is not a hard cap.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import gpu_lease as GL  # noqa: E402

CONTRACT_VERSION = "of2.g1.compute_device.v1"
DEVICES = ("cpu", "cuda")
HIDDEN = ("", "-1", "none", "nodevfiles")            # CUDA_VISIBLE_DEVICES values that hide every GPU


class DeviceError(RuntimeError):
    """A device declaration, fit or replay this contract refuses. ``code`` is stable and machine-readable."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False,
                                     default=str).encode("utf-8")).hexdigest()


def _xgb():
    try:
        import xgboost
    except ImportError as e:                                       # pragma: no cover - xgboost is installed here
        raise DeviceError("NO_XGBOOST", str(e)) from None
    return xgboost


# ---------------------------------------------------------------------------------------------- device record
@dataclass(frozen=True)
class DeviceRecord:
    python: str
    numpy: str
    xgboost: str
    scikit_learn: Optional[str]
    platform: str
    xgboost_use_cuda: bool
    xgboost_cuda_version: Optional[str]
    gpu_name: Optional[str]
    gpu_driver: Optional[str]
    gpu_memory_total_mib: Optional[int]
    cuda_visible_devices: Optional[str]

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        return _sha({"contract": CONTRACT_VERSION, "record": self.as_dict()})


def device_record(status_fn: Callable[[], Optional[Dict[str, Any]]] = GL.gpu_status,
                  build_info: Optional[Mapping[str, Any]] = None,
                  environ: Mapping[str, str] = os.environ) -> DeviceRecord:
    xgb = _xgb()
    info = dict(xgb.build_info() if build_info is None else build_info)
    cuda = info.get("CUDA_VERSION")
    st = status_fn()
    try:
        import sklearn
        skl: Optional[str] = sklearn.__version__
    except ImportError:                                            # pragma: no cover
        skl = None
    return DeviceRecord(
        python=platform.python_version(), numpy=np.__version__, xgboost=xgb.__version__, scikit_learn=skl,
        platform=f"{platform.system()} {platform.release()} {platform.machine()}",
        xgboost_use_cuda=bool(info.get("USE_CUDA")),
        xgboost_cuda_version=".".join(str(x) for x in cuda) if isinstance(cuda, (list, tuple)) else (
            str(cuda) if cuda else None),
        gpu_name=st["name"] if st else None, gpu_driver=st["driver"] if st else None,
        gpu_memory_total_mib=int(st["total_mib"]) if st else None,
        cuda_visible_devices=environ.get("CUDA_VISIBLE_DEVICES"))


def declared(device: Any) -> str:
    """The device a run declares: exactly ``cpu`` or ``cuda``."""
    if device == "auto":
        raise DeviceError("BAD_DEVICE", "'auto' is diagnostic only (see diagnose); declare cpu or cuda")
    if device not in DEVICES:
        raise DeviceError("BAD_DEVICE", f"{device!r}: declare cpu or cuda")
    return device


def cuda_problems(record: DeviceRecord) -> List[str]:
    """Why CUDA cannot be used according to the record alone (an empty list is not yet proof that it can)."""
    out = []
    if not record.xgboost_use_cuda:
        out.append("this xgboost build has no CUDA support")
    if record.gpu_name is None:
        out.append("no NVIDIA GPU or nvidia-smi found")
    hidden = record.cuda_visible_devices
    if hidden is not None and hidden.strip().lower() in HIDDEN:
        out.append(f"CUDA_VISIBLE_DEVICES={hidden!r} hides every GPU")
    return out


def diagnose(record: DeviceRecord) -> Dict[str, Any]:
    """What an automatic choice would be. Information only: no run may use it in place of a declared device."""
    problems = cuda_problems(record)
    return {"diagnostic_only": True, "would_choose": "cpu" if problems else "cuda", "cuda_problems": problems,
            "note": "a declared CUDA run is still probed, leased and checked after the fit"}


# ---------------------------------------------------------------------------------------------- device actually used
def actual_device(booster) -> str:
    """The device in the booster's own saved configuration: ``cpu`` or ``cuda`` (``cuda:0`` reads as ``cuda``)."""
    try:
        dev = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
    except (KeyError, TypeError, ValueError) as e:
        raise DeviceError("DEVICE_UNKNOWN", f"the booster configuration states no device ({e!r})") from None
    dev = str(dev).lower()
    if dev == "cpu":
        return "cpu"
    if dev == "cuda" or dev.startswith("cuda:") or dev == "gpu" or dev.startswith("gpu:"):
        return "cuda"
    raise DeviceError("DEVICE_UNKNOWN", f"unrecognised booster device {dev!r}")


def probe_cuda() -> str:
    """Fit one tiny tree declared for CUDA and report where it actually ran (``cuda`` or ``cpu``). Raises
    ``CUDA_UNAVAILABLE`` when the library refuses outright."""
    xgb = _xgb()
    x = np.arange(64, dtype=np.float32).reshape(32, 2)
    y = (np.arange(32) % 2).astype(int)
    try:
        m = xgb.XGBClassifier(n_estimators=1, max_depth=1, tree_method="hist", device="cuda", n_jobs=1, verbosity=0)
        m.fit(x, y)
    except Exception as e:                                         # xgboost raises its own error types
        raise DeviceError("CUDA_UNAVAILABLE", f"a CUDA probe fit failed: {type(e).__name__}: {str(e)[:200]}") from None
    return actual_device(m.get_booster())


# ---------------------------------------------------------------------------------------------- workloads
@dataclass(frozen=True)
class Workload:
    name: str
    max_rows: int
    max_features: int
    max_trees: int
    max_depth: int
    need_mib: int                     # declared VRAM need for a CUDA fit: measured peak above idle, plus a margin

    def check(self, rows: int, features: int, trees: int, depth: int) -> None:
        over = [f"{k} {got} > {limit}" for k, got, limit in (
            ("rows", rows, self.max_rows), ("features", features, self.max_features),
            ("trees", trees, self.max_trees), ("depth", depth, self.max_depth)) if got > limit]
        if over:
            raise DeviceError("WORKLOAD_TOO_LARGE", f"{self.name}: {'; '.join(over)} (benchmarked limit)")


WORKLOADS: Dict[str, Workload] = {w.name: w for w in (
    Workload("i3_small_fold", max_rows=2_000, max_features=16, max_trees=200, max_depth=3, need_mib=256),
    Workload("gbm_daily_115k", max_rows=120_000, max_features=16, max_trees=200, max_depth=3, need_mib=256),
    Workload("large_1m", max_rows=1_000_000, max_features=20, max_trees=300, max_depth=6, need_mib=512),
)}


# ---------------------------------------------------------------------------------------------- identity and replay
def _versions(record: DeviceRecord, device: str) -> Dict[str, Any]:
    v = {"python": record.python, "numpy": record.numpy, "xgboost": record.xgboost}
    if device == "cuda":
        v.update(xgboost_cuda_version=record.xgboost_cuda_version, gpu_name=record.gpu_name,
                 gpu_driver=record.gpu_driver)
    return v


def identity(spec: Mapping[str, Any], device: str, record: DeviceRecord) -> str:
    """Identity of a result: its specification, its declared device and the library (and for CUDA, GPU) versions."""
    device = declared(device)
    return _sha({"contract": CONTRACT_VERSION, "spec": dict(spec), "device": device,
                 "versions": _versions(record, device)})


def check_replay(provenance: Mapping[str, Any], device: str, record: DeviceRecord) -> None:
    """Refuse to reproduce a recorded result on another device or with other library versions."""
    device = declared(device)
    for key in ("declared_device", "actual_device", "versions", "identity", "spec"):
        if key not in provenance:
            raise DeviceError("PROVENANCE_MISSING", f"the recorded result carries no {key}")
    if provenance["declared_device"] != device or provenance["actual_device"] != device:
        raise DeviceError("REPLAY_MISMATCH", f"recorded on {provenance['actual_device']} (declared "
                                             f"{provenance['declared_device']}), replay declared {device}")
    now = _versions(record, device)
    differ = sorted(k for k in set(now) | set(provenance["versions"]) if now.get(k) != provenance["versions"].get(k))
    if differ:
        raise DeviceError("REPLAY_MISMATCH", "versions differ: " + "; ".join(
            f"{k} {provenance['versions'].get(k)!r} -> {now.get(k)!r}" for k in differ))
    if identity(provenance["spec"], device, record) != provenance["identity"]:
        raise DeviceError("REPLAY_MISMATCH", "the recorded identity does not match its specification")


def check_provenance(provenance: Mapping[str, Any]) -> None:
    """A result without its full device provenance is refused."""
    need = ("contract", "declared_device", "actual_device", "device_record", "device_record_sha256", "versions",
            "workload", "lease", "spec", "identity", "booster_sha256")
    missing = [k for k in need if k not in provenance]
    if missing:
        raise DeviceError("PROVENANCE_MISSING", f"missing {missing}")
    if provenance["contract"] != CONTRACT_VERSION:
        raise DeviceError("PROVENANCE_MISSING", f"contract {provenance['contract']!r}")
    if provenance["declared_device"] != provenance["actual_device"] or provenance["declared_device"] not in DEVICES:
        raise DeviceError("DEVICE_MISMATCH", f"declared {provenance['declared_device']!r}, actual "
                                             f"{provenance['actual_device']!r}")
    if provenance["declared_device"] == "cuda" and (provenance["lease"] or {}).get("device") != "cuda":
        raise DeviceError("NO_LEASE", "a CUDA result without a granted GPU lease")
    if _sha({"contract": CONTRACT_VERSION, "record": provenance["device_record"]}) != provenance["device_record_sha256"]:
        raise DeviceError("PROVENANCE_MISSING", "the device record does not match its hash")


# ---------------------------------------------------------------------------------------------- the fit
@dataclass(frozen=True, eq=False)
class Fit:
    model: Any
    provenance: Dict[str, Any]


def require_cuda(record: DeviceRecord, lease, workload: Workload, probe: Callable[[], str] = probe_cuda) -> None:
    """Every refusal of a declared CUDA run that can be made before fitting. Nothing here falls back to the CPU."""
    problems = cuda_problems(record)
    if problems:
        raise DeviceError("CUDA_UNAVAILABLE", "; ".join(problems))
    rec = getattr(lease, "record", None) or {}
    if rec.get("device") != "cuda" or rec.get("released_utc"):
        raise DeviceError("NO_LEASE", "a declared CUDA run needs a GPU lease granted for cuda and still held "
                                      "(gpu_lease.training_lease)")
    if getattr(lease, "allow_cpu", True):
        raise DeviceError("NO_LEASE", "the lease may fall back to the CPU; a training lease must not")
    if int(rec.get("need_mib") or 0) < workload.need_mib:
        raise DeviceError("NO_LEASE", f"the lease declares {rec.get('need_mib')} MiB, below the {workload.need_mib} "
                                      f"MiB of workload {workload.name}")
    where = probe()
    if where != "cuda":
        raise DeviceError("CUDA_UNAVAILABLE", f"a probe fit declared for CUDA ran on {where}")


def fit_classifier(x, y, params: Mapping[str, Any], device: str, workload: str, lease=None,
                   record: Optional[DeviceRecord] = None, probe: Callable[[], str] = probe_cuda) -> Fit:
    """Fit an XGBoost classifier on the declared device and return it with its device provenance.
    ``params``: the estimator's parameters without ``device`` and ``tree_method`` (always ``hist``)."""
    device = declared(device)
    if workload not in WORKLOADS:
        raise DeviceError("UNKNOWN_WORKLOAD", f"{workload!r}; known: {sorted(WORKLOADS)}")
    wl = WORKLOADS[workload]
    params = dict(params)
    for fixed in ("device", "tree_method"):
        if fixed in params:
            raise DeviceError("BAD_PARAMS", f"{fixed} is set by the contract, not by the caller")
    for needed in ("n_estimators", "max_depth", "random_state", "n_jobs"):
        if needed not in params:
            raise DeviceError("BAD_PARAMS", f"{needed} must be stated")
    x = np.asarray(x)
    if x.ndim != 2 or len(x) != len(y):
        raise DeviceError("BAD_INPUT", "x must be a 2-D matrix with one row per label")
    wl.check(int(x.shape[0]), int(x.shape[1]), int(params["n_estimators"]), int(params["max_depth"]))
    record = record or device_record()
    if device == "cuda":
        require_cuda(record, lease, wl, probe)
    xgb = _xgb()
    model = xgb.XGBClassifier(**params, tree_method="hist", device=device)
    model.fit(x, y)
    booster = model.get_booster()
    actual = actual_device(booster)
    if actual != device:
        raise DeviceError("DEVICE_MISMATCH", f"declared {device}, but the fitted booster's configuration says "
                                             f"{actual}: result refused")
    spec = {"estimator": "xgboost.XGBClassifier", "tree_method": "hist", "params": params, "workload": wl.name,
            "rows": int(x.shape[0]), "features": int(x.shape[1])}
    provenance = {
        "contract": CONTRACT_VERSION, "declared_device": device, "actual_device": actual,
        "actual_device_source": "booster.save_config() learner.generic_param.device",
        "device_record": record.as_dict(), "device_record_sha256": record.sha256,
        "versions": _versions(record, device), "workload": asdict(wl),
        "lease": dict(getattr(lease, "record", None) or {}) if device == "cuda" else None,
        "spec": spec, "identity": identity(spec, device, record),
        "booster_sha256": hashlib.sha256(bytes(booster.save_raw("ubj"))).hexdigest()}
    check_provenance(provenance)
    return Fit(model=model, provenance=provenance)


def predict_proba(fit: Fit, x) -> np.ndarray:
    """Probability of class 1 from a contract fit, on the device it was fitted on."""
    check_provenance(fit.provenance)
    return fit.model.predict_proba(np.asarray(x))[:, 1]
