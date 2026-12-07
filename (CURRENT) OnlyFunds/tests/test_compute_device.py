"""G1 compute-device contract: declared device, fail-closed CUDA, device read back after the fit, identity, replay.

The GPU is never used here. nvidia-smi, the build information, the lease and the CUDA probe are injected, and
every real fit is a small CPU fit on seeded synthetic rows. The real CUDA exercise is the separate benchmark.
"""
import ast
import dataclasses
import json
import os
import re
import sys

import numpy as np
import pytest

xgb = pytest.importorskip("xgboost", reason="xgboost is not installed: the device contract's fits cannot run")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))
import compute_device as CD  # noqa: E402

GPU = {"name": "NVIDIA GeForce RTX 3060 Ti", "total_mib": 8192, "used_mib": 600, "free_mib": 7592, "driver": "621.01"}
BUILD = {"USE_CUDA": True, "CUDA_VERSION": [12, 4]}
PARAMS = dict(n_estimators=20, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
              random_state=7, n_jobs=1, verbosity=0)


def record(gpu=GPU, build=BUILD, env=None):
    return CD.device_record(status_fn=lambda: gpu, build_info=build, environ=env or {})


def rows(n=400, k=6, seed=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, k)).astype(np.float32)
    return x, (x[:, 0] + r.normal(size=n) > 0).astype(int)


class Lease:
    """A lease as the training lease leaves it once granted (no GPU touched)."""
    def __init__(self, device="cuda", need=512, allow_cpu=False, released=False):
        self.allow_cpu = allow_cpu
        self.record = {"device": device, "need_mib": need, "reserve_mib": 1024, "reason": "test", "gpu": GPU}
        if released:
            self.record["released_utc"] = "2026-11-14T04:00:00+00:00"


def never():
    raise AssertionError("the probe must not be reached")


def refused(code, fn, *a, **k):
    with pytest.raises(CD.DeviceError) as e:
        fn(*a, **k)
    assert e.value.code == code, (e.value.code, e.value.detail)
    return e.value


@pytest.fixture
def no_fit(monkeypatch):
    """Any estimator fit is an error: for refusals that must happen before fitting."""
    def boom(self, *a, **k):
        raise AssertionError("a fit was started")
    monkeypatch.setattr(xgb.XGBClassifier, "fit", boom)


@pytest.fixture
def fits_on_cpu_whatever_is_declared(monkeypatch):
    """What xgboost 2.1.4 does on this host when CUDA is hidden: it trains on the CPU without raising."""
    real = xgb.XGBClassifier

    class Fallback(real):
        def __init__(self, **kw):
            kw["device"] = "cpu"
            super().__init__(**kw)
    monkeypatch.setattr(xgb, "XGBClassifier", Fallback)


# ---------------------------------------------------------------------------------------------- record and declaration
def test_the_device_record_is_frozen_hashable_and_built_without_torch():
    r = record()
    assert r.as_dict() == {
        "python": sys.version.split()[0], "numpy": np.__version__, "xgboost": xgb.__version__,
        "scikit_learn": r.scikit_learn, "platform": r.platform, "xgboost_use_cuda": True,
        "xgboost_cuda_version": "12.4", "gpu_name": "NVIDIA GeForce RTX 3060 Ti", "gpu_driver": "621.01",
        "gpu_memory_total_mib": 8192, "cuda_visible_devices": None}
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.gpu_driver = "0"
    assert hash(r) == hash(record()) and r == record() and len({r, record()}) == 1
    assert r.sha256 == record().sha256 and len(r.sha256) == 64
    assert record(gpu=dict(GPU, driver="700.00")).sha256 != r.sha256
    none = record(gpu=None, build={"USE_CUDA": False})
    assert (none.gpu_name, none.gpu_driver, none.gpu_memory_total_mib, none.xgboost_cuda_version) == (None,) * 4
    assert none.xgboost_use_cuda is False
    assert record(env={"CUDA_VISIBLE_DEVICES": "-1"}).cuda_visible_devices == "-1"
    assert "import torch" not in open(CD.__file__, encoding="utf-8").read()
    real = CD.device_record(status_fn=lambda: None)                 # the real build information of this install
    assert real.xgboost == xgb.__version__ and isinstance(real.xgboost_use_cuda, bool)


def test_only_cpu_or_cuda_can_be_declared_and_auto_is_diagnostic():
    assert CD.declared("cpu") == "cpu" and CD.declared("cuda") == "cuda"
    for bad in ("auto", None, "", "gpu", "CUDA", "cuda:0", 0, "cpu "):
        e = refused("BAD_DEVICE", CD.declared, bad)
    assert "diagnostic only" in refused("BAD_DEVICE", CD.declared, "auto").detail
    assert CD.diagnose(record()) == {"diagnostic_only": True, "would_choose": "cuda", "cuda_problems": [],
                                     "note": CD.diagnose(record())["note"]}
    d = CD.diagnose(record(gpu=None))
    assert d["would_choose"] == "cpu" and d["cuda_problems"] == ["no NVIDIA GPU or nvidia-smi found"]
    x, y = rows()
    refused("BAD_DEVICE", CD.fit_classifier, x, y, PARAMS, "auto", "i3_small_fold")   # never a run's device
    assert CD.cuda_problems(record(build={"USE_CUDA": False})) == ["this xgboost build has no CUDA support"]
    for hidden in ("-1", "", " ", "NoDevFiles"):
        assert "hides every GPU" in CD.cuda_problems(record(env={"CUDA_VISIBLE_DEVICES": hidden}))[0]
    assert CD.cuda_problems(record(env={"CUDA_VISIBLE_DEVICES": "0"})) == []


# ---------------------------------------------------------------------------------------------- CPU fits
def test_a_cpu_fit_carries_its_full_device_provenance_and_repeats_exactly():
    x, y = rows()
    a = CD.fit_classifier(x, y, PARAMS, "cpu", "i3_small_fold", record=record())
    p = a.provenance
    assert (p["declared_device"], p["actual_device"], p["lease"]) == ("cpu", "cpu", None)
    assert p["contract"] == CD.CONTRACT_VERSION and p["device_record"] == record().as_dict()
    assert p["device_record_sha256"] == record().sha256 and p["workload"]["name"] == "i3_small_fold"
    assert p["versions"] == {"python": sys.version.split()[0], "numpy": np.__version__, "xgboost": xgb.__version__}
    assert p["spec"] == {"estimator": "xgboost.XGBClassifier", "tree_method": "hist", "params": PARAMS,
                         "workload": "i3_small_fold", "rows": 400, "features": 6}
    assert p["identity"] == CD.identity(p["spec"], "cpu", record()) and len(p["booster_sha256"]) == 64
    json.dumps(p)                                                  # a plain, serialisable record
    CD.check_provenance(p)
    b = CD.fit_classifier(x, y, PARAMS, "cpu", "i3_small_fold", record=record())
    assert b.provenance == p and np.array_equal(CD.predict_proba(a, x), CD.predict_proba(b, x))
    other = CD.fit_classifier(x, y, dict(PARAMS, random_state=8), "cpu", "i3_small_fold", record=record())
    assert other.provenance["identity"] != p["identity"] and other.provenance["booster_sha256"] != p["booster_sha256"]
    assert CD.actual_device(a.model.get_booster()) == "cpu"


def test_the_device_is_read_from_the_booster_configuration():
    class Booster:
        def __init__(self, cfg):
            self.cfg = cfg

        def save_config(self):
            return self.cfg

    def cfg(dev):
        return json.dumps({"learner": {"generic_param": {"device": dev}}})
    assert [CD.actual_device(Booster(cfg(d))) for d in ("cpu", "cuda", "cuda:0", "CUDA:1", "gpu")] == [
        "cpu", "cuda", "cuda", "cuda", "cuda"]
    for bad in (cfg("fpga"), "{}", "not json", json.dumps({"learner": {}})):
        refused("DEVICE_UNKNOWN", CD.actual_device, Booster(bad))


# ---------------------------------------------------------------------------------------------- fail-closed CUDA
@pytest.mark.parametrize("rec,lease,probe,code,text", [
    (dict(build={"USE_CUDA": False}), Lease(), never, "CUDA_UNAVAILABLE", "no CUDA support"),
    (dict(gpu=None), Lease(), never, "CUDA_UNAVAILABLE", "no NVIDIA GPU"),
    (dict(env={"CUDA_VISIBLE_DEVICES": "-1"}), Lease(), never, "CUDA_UNAVAILABLE", "hides every GPU"),
    ({}, None, never, "NO_LEASE", "needs a GPU lease"),
    ({}, Lease(device="cpu"), never, "NO_LEASE", "needs a GPU lease"),
    ({}, Lease(released=True), never, "NO_LEASE", "still held"),
    ({}, Lease(allow_cpu=True), never, "NO_LEASE", "fall back to the CPU"),
    ({}, Lease(need=100), never, "NO_LEASE", "below the 256 MiB"),
    ({}, Lease(), lambda: "cpu", "CUDA_UNAVAILABLE", "ran on cpu"),
])
def test_a_declared_cuda_run_is_refused_before_fitting_and_never_falls_back(no_fit, rec, lease, probe, code, text):
    x, y = rows()
    e = refused(code, CD.fit_classifier, x, y, PARAMS, "cuda", "i3_small_fold", lease=lease, record=record(**rec),
                probe=probe)
    assert text in e.detail


def test_a_probe_that_fails_outright_is_a_refusal(monkeypatch, no_fit):
    assert refused("CUDA_UNAVAILABLE", CD.probe_cuda).detail.startswith("a CUDA probe fit failed: AssertionError")


def test_a_silent_cpu_fallback_is_caught_by_the_probe_and_after_the_fit(fits_on_cpu_whatever_is_declared):
    x, y = rows()
    assert CD.probe_cuda() == "cpu"                                 # declared for CUDA, ran on the CPU: reported so
    refused("CUDA_UNAVAILABLE", CD.fit_classifier, x, y, PARAMS, "cuda", "i3_small_fold", lease=Lease(),
            record=record())
    # even with a probe that wrongly says cuda, the fitted booster's own configuration is checked
    e = refused("DEVICE_MISMATCH", CD.fit_classifier, x, y, PARAMS, "cuda", "i3_small_fold", lease=Lease(),
                record=record(), probe=lambda: "cuda")
    assert "declared cuda" in e.detail and "says cpu" in e.detail and "refused" in e.detail


def test_a_cpu_run_whose_booster_says_cuda_is_refused_too(monkeypatch):
    x, y = rows()
    monkeypatch.setattr(CD, "actual_device", lambda booster: "cuda")
    refused("DEVICE_MISMATCH", CD.fit_classifier, x, y, PARAMS, "cpu", "i3_small_fold", record=record())


# ---------------------------------------------------------------------------------------------- workload bounds
def test_the_job_is_checked_against_its_benchmarked_workload_before_fitting(no_fit):
    wl = CD.WORKLOADS
    assert set(wl) == {"i3_small_fold", "gbm_daily_115k", "large_1m"}
    assert all(w.need_mib >= 256 and w.max_rows > 0 for w in wl.values())
    x, y = rows(n=2001)
    assert "rows 2001 > 2000" in refused("WORKLOAD_TOO_LARGE", CD.fit_classifier, x, y, PARAMS, "cpu",
                                         "i3_small_fold", record=record()).detail
    x, y = rows(k=17)
    refused("WORKLOAD_TOO_LARGE", CD.fit_classifier, x, y, PARAMS, "cpu", "i3_small_fold", record=record())
    x, y = rows()
    for bad in (dict(PARAMS, n_estimators=201), dict(PARAMS, max_depth=4)):
        refused("WORKLOAD_TOO_LARGE", CD.fit_classifier, x, y, bad, "cpu", "i3_small_fold", record=record())
    refused("UNKNOWN_WORKLOAD", CD.fit_classifier, x, y, PARAMS, "cpu", "anything", record=record())
    for bad in (dict(PARAMS, device="cuda"), dict(PARAMS, tree_method="approx")):
        refused("BAD_PARAMS", CD.fit_classifier, x, y, bad, "cpu", "i3_small_fold", record=record())
    for drop in ("random_state", "n_jobs", "n_estimators", "max_depth"):
        refused("BAD_PARAMS", CD.fit_classifier, x, y, {k: v for k, v in PARAMS.items() if k != drop}, "cpu",
                "i3_small_fold", record=record())
    refused("BAD_INPUT", CD.fit_classifier, x[:, 0], y, PARAMS, "cpu", "i3_small_fold", record=record())
    refused("BAD_INPUT", CD.fit_classifier, x, y[:-1], PARAMS, "cpu", "i3_small_fold", record=record())
    wl["large_1m"].check(1_000_000, 20, 300, 6)
    refused("WORKLOAD_TOO_LARGE", wl["large_1m"].check, 1_000_001, 20, 300, 6)


# ---------------------------------------------------------------------------------------------- identity and replay
def cuda_fit(monkeypatch, rec=None):
    """A CUDA provenance without a GPU: a CPU fit whose device read-back is mocked to say cuda."""
    x, y = rows()
    real = xgb.XGBClassifier

    class OnCpu(real):                                              # the GPU is never touched by a test
        def __init__(self, **kw):
            kw["device"] = "cpu"
            super().__init__(**kw)
    with monkeypatch.context() as m:
        m.setattr(xgb, "XGBClassifier", OnCpu)
        m.setattr(CD, "actual_device", lambda booster: "cuda")
        return CD.fit_classifier(x, y, PARAMS, "cuda", "i3_small_fold", lease=Lease(), record=rec or record(),
                                 probe=lambda: "cuda")


def test_cpu_and_cuda_results_never_share_an_identity(monkeypatch):
    x, y = rows()
    cpu = CD.fit_classifier(x, y, PARAMS, "cpu", "i3_small_fold", record=record()).provenance
    cuda = cuda_fit(monkeypatch).provenance
    assert cpu["spec"] == cuda["spec"] and cpu["identity"] != cuda["identity"]
    assert cuda["lease"]["device"] == "cuda" and cuda["declared_device"] == cuda["actual_device"] == "cuda"
    assert cuda["versions"] == dict(cpu["versions"], xgboost_cuda_version="12.4", gpu_driver="621.01",
                                    gpu_name="NVIDIA GeForce RTX 3060 Ti")
    spec = cpu["spec"]
    newer = dataclasses.replace(record(), xgboost="2.1.5")
    driver = record(gpu=dict(GPU, driver="700.00"))
    assert len({CD.identity(spec, "cpu", record()), CD.identity(spec, "cuda", record()),
                CD.identity(spec, "cpu", newer), CD.identity(spec, "cuda", driver),
                CD.identity(dict(spec, rows=401), "cpu", record())}) == 5
    assert CD.identity(spec, "cpu", driver) == CD.identity(spec, "cpu", record())   # a CPU result ignores the driver
    refused("BAD_DEVICE", CD.identity, spec, "auto", record())


def test_replay_refuses_another_device_or_library_version(monkeypatch):
    x, y = rows()
    cpu = CD.fit_classifier(x, y, PARAMS, "cpu", "i3_small_fold", record=record()).provenance
    cuda = cuda_fit(monkeypatch).provenance
    CD.check_replay(cpu, "cpu", record())
    CD.check_replay(cuda, "cuda", record())
    CD.check_replay(cpu, "cpu", record(gpu=None, build={"USE_CUDA": False}))        # a CPU replay needs no GPU
    assert "recorded on cpu" in refused("REPLAY_MISMATCH", CD.check_replay, cpu, "cuda", record()).detail
    refused("REPLAY_MISMATCH", CD.check_replay, cuda, "cpu", record())
    e = refused("REPLAY_MISMATCH", CD.check_replay, cpu, "cpu", dataclasses.replace(record(), xgboost="2.1.5"))
    assert "xgboost" in e.detail and "2.1.5" in e.detail
    refused("REPLAY_MISMATCH", CD.check_replay, cpu, "cpu", dataclasses.replace(record(), numpy="9.9.9"))
    assert "gpu_driver" in refused("REPLAY_MISMATCH", CD.check_replay, cuda, "cuda",
                                   record(gpu=dict(GPU, driver="700.00"))).detail
    refused("REPLAY_MISMATCH", CD.check_replay, cuda, "cuda", record(build={"USE_CUDA": True, "CUDA_VERSION": [12, 6]}))
    refused("REPLAY_MISMATCH", CD.check_replay, dict(cpu, spec=dict(cpu["spec"], rows=1)), "cpu", record())
    refused("PROVENANCE_MISSING", CD.check_replay, {k: v for k, v in cpu.items() if k != "versions"}, "cpu", record())
    refused("BAD_DEVICE", CD.check_replay, cpu, "auto", record())


def test_a_result_without_its_device_provenance_is_refused(monkeypatch):
    x, y = rows()
    fit = CD.fit_classifier(x, y, PARAMS, "cpu", "i3_small_fold", record=record())
    p = fit.provenance
    for key in ("declared_device", "actual_device", "device_record", "lease", "versions", "booster_sha256",
                "identity", "workload"):
        refused("PROVENANCE_MISSING", CD.check_provenance, {k: v for k, v in p.items() if k != key})
    refused("PROVENANCE_MISSING", CD.check_provenance, dict(p, contract="of2.g1.compute_device.v0"))
    refused("PROVENANCE_MISSING", CD.check_provenance, dict(p, device_record=dict(p["device_record"], gpu_driver="1")))
    refused("DEVICE_MISMATCH", CD.check_provenance, dict(p, actual_device="cuda"))
    refused("DEVICE_MISMATCH", CD.check_provenance, dict(p, declared_device="auto", actual_device="auto"))
    cuda = cuda_fit(monkeypatch).provenance
    CD.check_provenance(cuda)
    refused("NO_LEASE", CD.check_provenance, dict(cuda, lease=None))
    refused("NO_LEASE", CD.check_provenance, dict(cuda, lease=dict(cuda["lease"], device="cpu")))
    broken = CD.Fit(model=fit.model, provenance=dict(p, actual_device="cuda"))
    refused("DEVICE_MISMATCH", CD.predict_proba, broken, x)         # no forecast from a result that fails the check


# ---------------------------------------------------------------------------------------------- boundary
def test_the_contract_is_research_code_without_torch_and_enables_nothing_by_itself():
    src = open(os.path.join(ROOT, "research", "compute_device.py"), encoding="utf-8").read()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert mods <= {"__future__", "hashlib", "json", "os", "platform", "sys", "dataclasses", "typing", "numpy",
                    "xgboost", "sklearn", "gpu_lease"}, mods
    for bad in ("import torch", "requests", "urllib", "socket", "subprocess", "place_order", "API_SECRET",
                "allow_trading", "LIVE_TRADING_LOCKED", "state/", "read_csv", "open(", "auto_explore",
                "experiment_registry"):
        assert bad not in src, bad
    assert 'device="cuda"' in src and src.count('device="cuda"') == 1               # only the probe names CUDA itself
    users = []
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in (".git", ".venv", "venv", "__pycache__", "tests", "state", "data")]
        for fn in files:
            if fn.endswith(".py") and fn != "compute_device.py":
                text = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if re.search(r"^\s*(from|import)\s+(research\.)?compute_device\b", text, re.M):
                    users.append(os.path.relpath(os.path.join(d, fn), ROOT))
    assert users == []                                              # no workload uses a device through it yet
