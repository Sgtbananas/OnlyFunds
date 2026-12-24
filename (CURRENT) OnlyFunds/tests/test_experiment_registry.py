"""Unified experiment registry (research/experiment_registry.py, I1): synthetic fixtures only, offline.

No test reads or writes the real registers, the real hypothesis register or state/research_registry.
"""
import ast
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "research"))
import experiment_registry as XR  # noqa: E402
from core.research_engine.jobs import canonical, digest_line, sha256_bytes  # noqa: E402

T0 = datetime(2026, 11, 13, 1, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


def protocol(name="main", amends=None, **kw):
    m = {"schema": XR.SCHEMA, "kind": "protocol", "name": name, "gates": {"dsr_min": 0.95, "holm_alpha": 0.05},
         "statistical_procedure": "deflated Sharpe over the declared population; Holm", "multiplicity": "search-wide",
         "effective_trials_method": None, "costs": {"fee": 0.002}, "validation_windows": [],
         "approved_by": "owner (test)", "approval_ref": "test"}
    if amends:
        m["amends"] = amends
    m.update(kw)
    return m


def experiment(pid, family="breakout", params=None, universe="u25", cls=XR.EXPLORATORY, role=XR.EXPLORATION,
               window=("2019-01-01", "2024-12-31"), fps=None, kind="specialist", **kw):
    m = {"schema": XR.SCHEMA, "kind": "experiment", "hypothesis": "a test hypothesis", "experiment_kind": kind,
         "family": family, "params": params if params is not None else {"entry_n": 20, "exit_n": 10},
         "universe": universe, "code_hashes": {"research/x.py": "a" * 64},
         "data_fingerprints": fps or {"panel": "f" * 64}, "feature_version": "v1", "data_role": role,
         "data_window": {"from": window[0], "to": window[1]}, "selection_rule": "fixed grid", "costs": {"fee": 0.002},
         "protocol_id": pid, "evidence_class": cls}
    m.update(kw)
    return m


def study(pid, cls=XR.FORWARD, obs="2026-11-14T00:00:00+00:00", cands=None, **kw):
    m = {"schema": XR.SCHEMA, "kind": "study", "evidence_class": cls, "title": "forward test",
         "candidates": cands or [XR.candidate_key("breakout", {"entry_n": 20, "exit_n": 10})],
         "decision_rule": "declared", "horizon": "14 days", "confidence_procedure": "one-sided 95% Clopper-Pearson",
         "observations_from": obs, "data_source": "public daily bars", "costs": {"fee": 0.002}, "protocol_id": pid}
    m.update(kw)
    return m


def new_registry(tmp_path, clock=None):
    r = XR.Registry(str(tmp_path / "reg"), now_fn=clock or Clock())
    r.init()
    pid = r.register_protocol(protocol())["protocol_id"]
    return r, pid


# ---------------------------------------------------------------------------------------------- legacy fixtures
def _chain(entries):
    lines, prev = [], "0" * 64
    for e in entries:
        line = canonical({**e, "prev_sha256": prev})
        lines.append(line)
        prev = digest_line(line)
    return lines


def legacy_register(folder, n_before=2, n_after=1, with_results=True, amend=True):
    """A register in the auto_explore v1 format: trials, an amendment, more trials, then results."""
    os.makedirs(os.path.join(folder, "trials"), exist_ok=True)
    with open(os.path.join(folder, "PROTOCOL.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"gates": {"dev_deflated_sharpe_min": 0.95, "val_holm_alpha": 0.05}}, f)
    entries, k = [], 0

    def trial():
        nonlocal k
        k += 1
        params = {"entry_n": 10 + k, "exit_n": 5, "btc": 0}
        return {"kind": "trial", "trial_id": f"EXP-{k:06d}", "family": "breakout", "params": params,
                "spec_hash": XR.candidate_key("breakout", params), "cycle": "c1", "panel_fingerprint": "p" * 64,
                "protocol_sha256": "q" * 64, "registered_utc": "2026-11-10T00:00:00+00:00"}
    entries += [trial() for _ in range(n_before)]
    if amend:
        entries.append({"kind": "amendment", "gates": {"dev_deflated_sharpe_min": 0.8, "val_holm_alpha": 0.2},
                        "previous": {"dev_deflated_sharpe_min": 0.95, "val_holm_alpha": 0.05},
                        "reason": "owner instruction", "by": "owner instruction in chat",
                        "amended_utc": "2026-11-10T20:56:05+00:00"})
    entries += [trial() for _ in range(n_after)]
    if with_results:
        for e in [x for x in entries if x["kind"] == "trial"]:
            data = (canonical({"trial_id": e["trial_id"], "main": {"return_pct": 1.0}}) + "\n").encode()
            with open(os.path.join(folder, "trials", e["trial_id"] + ".json"), "wb") as f:
                f.write(data)
            entries.append({"kind": "result", "trial_id": e["trial_id"], "result_sha256": sha256_bytes(data)})
    path = os.path.join(folder, "register.jsonl")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(x + "\n" for x in _chain(entries)))
    return path


def hypothesis_register(path):
    entries = [{"kind": "hypothesis", "id": "H-1", "statement": "s1", "registered_utc": "2026-11-01T00:00:00+00:00"},
               {"kind": "hypothesis", "id": "H-2", "statement": "s2", "registered_utc": "2026-11-01T00:00:00+00:00"},
               {"kind": "result", "id": "H-1", "verdict": "rejected", "recorded_utc": "2026-11-02T00:00:00+00:00"}]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(x + "\n" for x in _chain(entries)))
    return path


def sources(tmp_path):
    a = legacy_register(str(tmp_path / "legacy_a"))
    b = legacy_register(str(tmp_path / "legacy_b"))
    os.makedirs(str(tmp_path / "hyp"), exist_ok=True)
    h = hypothesis_register(str(tmp_path / "hyp" / "hypotheses.jsonl"))
    return [{"name": "a", "kind": "auto_explore_register", "path": a, "universe": "u25"},
            {"name": "b", "kind": "auto_explore_register", "path": b, "universe": "top50"},
            {"name": "hyp", "kind": "hypothesis_register", "path": h}]


def tree_hashes(folder):
    out = {}
    for d, _, files in os.walk(folder):
        for f in files:
            p = os.path.join(d, f)
            out[os.path.relpath(p, folder)] = sha256_bytes(open(p, "rb").read())
    return out


# ---------------------------------------------------------------------------------------------- 1-3 integrity
def test_a_missing_or_altered_manifest_fails_closed(tmp_path):
    r, pid = new_registry(tmp_path)
    e = r.register_experiment(experiment(pid))
    mpath = os.path.join(r.root, "manifests", e["manifest_sha"] + ".json")
    good = open(mpath, "rb").read()
    open(mpath, "wb").write(good.replace(b'"entry_n":20', b'"entry_n":21'))
    v = r.verify()
    assert not v["ok"] and any("altered" in p for p in v["problems"])
    before = open(r.path, "rb").read()
    with pytest.raises(XR.RegistryIntegrityError):
        r.register_experiment(experiment(pid, params={"entry_n": 50, "exit_n": 10}))
    with pytest.raises(XR.RegistryIntegrityError):
        r.issue_permit(e["exp_id"])
    assert open(r.path, "rb").read() == before                  # nothing written while the registry is not intact
    os.remove(mpath)
    assert any("missing" in p for p in r.verify()["problems"])
    open(mpath, "wb").write(good)
    assert r.verify()["ok"]
    with pytest.raises(XR.RegistryError, match="missing"):
        r.register_experiment({k: v for k, v in experiment(pid).items() if k != "code_hashes"})
    with pytest.raises(XR.RegistryError, match="empty required"):
        r.register_experiment(experiment(pid, code_hashes={}))  # nothing may be left unrecorded


def test_an_edited_or_reordered_record_breaks_the_chain(tmp_path):
    r, pid = new_registry(tmp_path)
    for n in range(3):
        r.register_experiment(experiment(pid, params={"entry_n": 20 + n, "exit_n": 10}))
    good = open(r.path, "rb").read()
    lines = good.decode().split("\n")
    edited = lines[:]
    edited[3] = edited[3].replace('"universe":"u25"', '"universe":"u26"')
    open(r.path, "w", encoding="utf-8", newline="\n").write("\n".join(edited))
    assert any("chain broken" in p or "not a valid" in p for p in r.verify()["problems"])
    swapped = lines[:]
    swapped[2], swapped[3] = swapped[3], swapped[2]
    open(r.path, "w", encoding="utf-8", newline="\n").write("\n".join(swapped))
    assert not r.verify()["ok"]
    open(r.path, "w", encoding="utf-8", newline="\n").write("\n".join(lines[:2] + lines[3:]))   # a deleted record
    assert not r.verify()["ok"]
    open(r.path, "wb").write(good)
    assert r.verify()["ok"]


def test_only_an_external_checkpoint_detects_a_consistent_rewrite(tmp_path):
    r, pid = new_registry(tmp_path)
    r.register_experiment(experiment(pid))
    r.register_experiment(experiment(pid, params={"entry_n": 30, "exit_n": 10}))
    with pytest.raises(XR.RegistryError, match="outside the registry"):
        r.write_checkpoint(os.path.join(r.root, "cp.json"))
    cp = str(tmp_path / "elsewhere" / "checkpoint.json")
    os.makedirs(os.path.dirname(cp))
    r.write_checkpoint(cp)
    assert r.verify([cp])["ok"]
    r.register_experiment(experiment(pid, params={"entry_n": 40, "exit_n": 10}))
    assert r.verify([cp])["ok"]                                 # later entries extend the checkpointed history
    # a complete, consistent rewrite: change a record and recompute the whole chain
    entries = [json.loads(x) for x in open(r.path, encoding="utf-8").read().split("\n") if x]
    entries[2]["universe"] = "rewritten"
    prev, out = "0" * 64, []
    for e in entries:
        e["prev_sha256"] = prev
        line = canonical(e)
        out.append(line)
        prev = digest_line(line)
    open(r.path, "w", encoding="utf-8", newline="\n").write("".join(x + "\n" for x in out))
    assert r.verify()["ok"]                                     # the registry alone cannot tell (the stated limit)
    bad = r.verify([cp])
    assert not bad["ok"] and "checkpoint" in bad["problems"][0]


# ---------------------------------------------------------------------------------------------- 4-5 accounting
def test_cross_universe_trials_duplicates_and_replicates_are_counted_apart(tmp_path):
    r, pid = new_registry(tmp_path)
    a = r.register_experiment(experiment(pid, universe="u25"))
    b = r.register_experiment(experiment(pid, universe="top50", fps={"panel": "e" * 64}))
    assert r.register_experiment(experiment(pid, universe="u25")) == a        # an identical retry is idempotent
    with pytest.raises(XR.RegistryError, match="duplicate trial"):
        r.register_experiment(experiment(pid, universe="u25", selection_rule="other wording"))
    rep = r.register_experiment(experiment(pid, universe="u25", selection_rule="rerun"), replicate_of=a["exp_id"])
    with pytest.raises(XR.RegistryError, match="replicate_of"):
        r.register_experiment(experiment(pid, params={"entry_n": 99, "exit_n": 10}), replicate_of=a["exp_id"])
    with pytest.raises(XR.RegistryError, match="member"):
        r.register_experiment(experiment(pid, family="ens", kind="ensemble"))
    ens = r.register_experiment(experiment(pid, family="ens", params={"w": "equal"}, kind="ensemble"),
                                depends_on=(a["exp_id"], b["exp_id"]))
    grid = [r.register_experiment(experiment(pid, params={"entry_n": n, "exit_n": 5}, kind="parameter_search",
                                             search_id="S1")) for n in (60, 70)]
    r.begin_attempt(r.issue_permit(grid[0]["exp_id"]))
    r.record_outcome(grid[0]["exp_id"], "failed", reason="numerical error")
    r.record_outcome(grid[1]["exp_id"], "abandoned", reason="budget")
    r.record_outcome(a["exp_id"], "completed", {"sharpe": 1.0})
    p = r.population()
    assert p["registered_experiments"] == 6 and p["distinct_candidates"] == 4
    assert p["completed"] == 1 and p["failed"] == 1 and p["abandoned"] == 1 and p["pending"] == 3
    assert p["attempted_experiments"] == 3
    dep = p["dependencies"]
    assert dep["candidates_tested_more_than_once"] == 1 and dep["experiments_sharing_a_candidate"] == 3
    assert dep["replicates"] == 1 and dep["experiments_with_members"] == 1 and dep["parameter_searches"] == 1
    assert p["by"]["universe"] == {"top50": 1, "u25": 5} and p["effective_independent_trials"] is None
    assert rep["replicate_of"] == a["exp_id"] and ens["depends_on"] == [a["exp_id"], b["exp_id"]]


def test_a_diagnostic_is_registered_but_can_never_select_or_be_promoted(tmp_path):
    r, pid = new_registry(tmp_path)
    e = r.register_experiment(experiment(pid))
    r.record_outcome(e["exp_id"], "completed", {"x": 1})
    d = r.register_diagnostic({"schema": XR.SCHEMA, "kind": "diagnostic", "purpose": "where do losses come from",
                               "targets": [e["exp_id"]], "code_hashes": {"diag.py": "b" * 64},
                               "data_fingerprints": {"panel": "f" * 64}})
    r.record_diagnostic_result(d["diag_id"], {"losses": "stops"})
    with pytest.raises(XR.RegistryError, match="diagnostic"):
        r.issue_permit(d["diag_id"])
    with pytest.raises(XR.RegistryError, match="diagnostic"):
        r.record_outcome(d["diag_id"], "completed", {"x": 1})
    with pytest.raises(XR.RegistryError, match="targets"):
        r.register_diagnostic({"schema": XR.SCHEMA, "kind": "diagnostic", "purpose": "p", "targets": ["XR-000099"],
                               "code_hashes": {"d": "b"}, "data_fingerprints": {"p": "f"}})
    sel = r.selection_population(sources=[])
    assert sel["eligible"] == [e["exp_id"]] and sel["diagnostics_excluded"] == 1
    assert r.population()["diagnostics"] == 1 and r.population()["registered_experiments"] == 1


# ---------------------------------------------------------------------------------------------- 6-7 classes, protocols
def test_evidence_classes_cannot_be_upgraded_or_registered_without_a_locked_study(tmp_path):
    clock = Clock()
    r, pid = new_registry(tmp_path, clock)
    with pytest.raises(XR.RegistryError, match="EXPLORATORY or VALIDATION"):
        r.register_experiment(experiment(pid, cls=XR.CONFIRMATORY))
    with pytest.raises(XR.RegistryError, match="CONSUMED"):
        r.register_experiment(experiment(pid, role=XR.CONSUMED, window=("2025-01-01", "2025-12-31")))
    with pytest.raises(XR.RegistryError, match="ends on 2024-12-31"):
        r.register_experiment(experiment(pid, window=("2019-01-01", "2025-01-01")))
    with pytest.raises(XR.RegistryError, match="synthetic"):
        r.register_experiment(experiment(pid, role=XR.SYNTHETIC, cls=XR.VALIDATION))
    with pytest.raises(XR.RegistryError, match="locked study"):
        r.register_experiment(experiment(pid, cls=XR.FORWARD, role=XR.NEW, window=("2026-11-14", "2026-11-28")))
    # a study must be locked before its observations begin; its cutoffs are its own, not P4's 2027 dates
    with pytest.raises(XR.RegistryError, match="before the lock"):
        r.register_study(study(pid, obs="2026-11-12T00:00:00+00:00"))
    with pytest.raises(XR.RegistryError, match="own cutoffs"):
        r.register_study(study(pid, cls=XR.CONFIRMATORY))
    st = r.register_study(study(pid))
    assert st["lock_utc"] == XR.iso(T0)
    fwd = experiment(pid, cls=XR.FORWARD, role=XR.NEW, window=("2026-11-14", "2026-11-28"), fps={"live": "n" * 64})
    with pytest.raises(XR.RegistryError, match="belong to a study|locked study"):
        r.register_experiment(fwd)
    with pytest.raises(XR.RegistryError, match="before the study"):
        r.register_experiment(experiment(pid, cls=XR.FORWARD, role=XR.NEW, window=("2026-11-13", "2026-11-28"),
                                         fps={"live": "n" * 64}), study_id=st["study_id"])
    with pytest.raises(XR.RegistryError, match="frozen candidates"):
        r.register_experiment(experiment(pid, cls=XR.FORWARD, role=XR.NEW, window=("2026-11-14", "2026-11-28"),
                                         fps={"live": "n" * 64}, params={"entry_n": 99, "exit_n": 1}),
                              study_id=st["study_id"])
    ok = r.register_experiment(fwd, study_id=st["study_id"])
    assert ok["evidence_class"] == XR.FORWARD
    # data once used for exploration can never become validation (or anything higher)
    r.register_experiment(experiment(pid, fps={"panel": "x" * 64}))
    amended = r.register_protocol(protocol(amends=pid, validation_windows=[{"from": "2023-01-01",
                                                                             "to": "2024-12-31"}]))["protocol_id"]
    with pytest.raises(XR.RegistryError, match="no earlier experiment has used"):
        r.register_experiment(experiment(amended, cls=XR.VALIDATION, window=("2023-01-01", "2024-12-31"),
                                         fps={"panel": "x" * 64}))
    with pytest.raises(XR.RegistryError, match="validation window"):
        r.register_experiment(experiment(amended, cls=XR.VALIDATION, window=("2021-01-01", "2024-12-31"),
                                         fps={"panel": "y" * 64}))
    val = r.register_experiment(experiment(amended, cls=XR.VALIDATION, window=("2023-01-01", "2024-12-31"),
                                           fps={"panel": "y" * 64}))
    assert val["evidence_class"] == XR.VALIDATION
    with pytest.raises(XR.RegistryError, match="no earlier experiment has used"):   # validation data is single-use
        r.register_experiment(experiment(amended, cls=XR.VALIDATION, window=("2023-01-01", "2024-12-31"),
                                         fps={"panel": "y" * 64}, params={"entry_n": 5, "exit_n": 2}))
    assert not any(k for k in XR.ENTRY_KINDS if "class" in k or "reclass" in k)   # no reclassification exists
    assert XR.EXPLORATION_END == __import__("core.research_engine.datasets", fromlist=["x"]).EXPLORATION_END


def test_a_protocol_amendment_applies_only_to_later_experiments(tmp_path):
    r, p1 = new_registry(tmp_path)
    e1 = r.register_experiment(experiment(p1))
    with pytest.raises(XR.RegistryError, match="reuse an existing name"):
        r.register_protocol(protocol())
    with pytest.raises(XR.RegistryError, match="empty required"):
        r.register_protocol(protocol(amends=p1, approved_by=""))
    p2 = r.register_protocol(protocol(amends=p1, gates={"dsr_min": 0.8, "holm_alpha": 0.2}))["protocol_id"]
    with pytest.raises(XR.RegistryError, match="current head"):
        r.register_protocol(protocol(amends=p1, gates={"dsr_min": 0.5}))   # only the head can be amended
    with pytest.raises(XR.RegistryError, match="superseded"):
        r.register_experiment(experiment(p1, params={"entry_n": 21, "exit_n": 10}))
    e2 = r.register_experiment(experiment(p2, params={"entry_n": 21, "exit_n": 10}))
    v = r.view()
    assert v.experiments[e1["exp_id"]]["protocol_id"] == p1 and v.experiments[e2["exp_id"]]["protocol_id"] == p2
    assert v.manifests[v.protocols[p1]["manifest_sha"]]["gates"]["dsr_min"] == 0.95    # the original is intact


# ---------------------------------------------------------------------------------------------- 8 legacy
def test_legacy_registers_are_imported_read_only_and_repeat_syncs_change_nothing(tmp_path):
    srcs = sources(tmp_path)
    before = {s["name"]: tree_hashes(os.path.dirname(s["path"])) for s in srcs}
    r = XR.Registry(str(tmp_path / "reg"), now_fn=Clock())
    r.init()
    out = r.sync_legacy(srcs)
    assert out["imported_source_lines"] == {"a": 7, "b": 7, "hyp": 3}
    assert {s["name"]: tree_hashes(os.path.dirname(s["path"])) for s in srcs} == before     # sources only read
    p = r.population()
    assert p["registered_experiments"] == 6 and p["completed"] == 6 and p["distinct_candidates"] == 3
    assert p["registered_hypotheses"] == 2 and p["hypotheses_with_a_result"] == 1      # lines are not tests
    assert p["by"]["evidence_class"] == {"EXPLORATORY": 6} and p["by_origin"]["a"] == 3
    v = r.view()
    heads = {e["origin"]["trial_id"]: v.manifests[v.protocols[e["protocol_id"]]["manifest_sha"]]["gates"]
             for e in v.experiments.values() if e["origin"]["source"] == "a"}
    assert heads["EXP-000001"]["dev_deflated_sharpe_min"] == 0.95      # registered before the amendment
    assert heads["EXP-000003"]["dev_deflated_sharpe_min"] == 0.8       # registered after it
    amended = [v.manifests[e["manifest_sha"]] for e in v.protocols.values()
               if v.manifests[e["manifest_sha"]].get("amends") and e["name"] == "legacy:a"][0]
    assert "including the 2 registered before" in amended["legacy_reports_applied_to"]
    reg_bytes = open(r.path, "rb").read()
    r.sync_legacy(srcs)
    assert open(r.path, "rb").read() == reg_bytes                       # a repeat writes nothing
    # new legacy lines are imported, and only those
    path_a = srcs[0]["path"]
    lines = open(path_a, encoding="utf-8").read().split("\n")[:-1]
    params = {"entry_n": 77, "exit_n": 5, "btc": 0}
    new = {"kind": "trial", "trial_id": "EXP-000004", "family": "breakout", "params": params,
           "spec_hash": XR.candidate_key("breakout", params), "cycle": "c2", "panel_fingerprint": "p" * 64,
           "protocol_sha256": "q" * 64, "registered_utc": "2026-11-11T00:00:00+00:00",
           "prev_sha256": digest_line(lines[-1])}
    open(path_a, "a", encoding="utf-8", newline="\n").write(canonical(new) + "\n")
    with pytest.raises(XR.SelectionRefused, match="not fully synchronised"):
        r.selection_population(srcs)
    r.sync_legacy(srcs)
    assert r.population()["registered_experiments"] == 7 and r.population()["pending"] == 1
    with pytest.raises(XR.SelectionRefused, match="no outcome yet"):
        r.selection_population(srcs)
    # a rewrite of already-imported legacy history is detected and refused
    lines = open(path_a, encoding="utf-8").read().split("\n")[:-1]
    first = json.loads(lines[0])
    first["cycle"] = "rewritten"
    rechained, prev = [], "0" * 64
    for i, line in enumerate([canonical(first)] + lines[1:]):
        e = json.loads(line)
        e["prev_sha256"] = prev
        rechained.append(canonical(e))
        prev = digest_line(rechained[-1])
    open(path_a, "w", encoding="utf-8", newline="\n").write("".join(x + "\n" for x in rechained))
    bad = r.verify()
    assert not bad["ok"] and any("rewritten" in p or "changed since" in p for p in bad["problems"])
    with pytest.raises(XR.RegistryIntegrityError):
        r.sync_legacy(srcs)


def test_an_altered_legacy_result_or_broken_legacy_chain_is_refused(tmp_path):
    srcs = sources(tmp_path)
    trial = os.path.join(os.path.dirname(srcs[0]["path"]), "trials", "EXP-000001.json")
    open(trial, "ab").write(b" ")
    r = XR.Registry(str(tmp_path / "reg"), now_fn=Clock())
    r.init()
    with pytest.raises(XR.RegistryError, match="missing or altered"):
        r.sync_legacy(srcs)
    srcs2 = sources(tmp_path / "second")
    r2 = XR.Registry(str(tmp_path / "reg2"), now_fn=Clock())
    r2.init()
    r2.sync_legacy(srcs2)
    trial2 = os.path.join(os.path.dirname(srcs2[1]["path"]), "trials", "EXP-000002.json")
    open(trial2, "ab").write(b" ")
    assert any("altered" in p for p in r2.verify()["problems"])         # detected after import as well
    path = srcs2[0]["path"]
    lines = open(path, encoding="utf-8").read().split("\n")
    lines[1] = lines[1].replace('"cycle":"c1"', '"cycle":"cX"')
    open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    with pytest.raises(XR.RegistryError, match="chain broken"):
        XR.Registry(str(tmp_path / "reg3"), now_fn=Clock()).sync_legacy(srcs2)


# -------------------------------------------------------------------------------------------- 9-10 concurrency, recovery
WRITER = r"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import experiment_registry as XR
r = XR.Registry(sys.argv[2])
pid = sys.argv[3]
for k in range(int(sys.argv[5])):
    m = {"schema": XR.SCHEMA, "kind": "experiment", "hypothesis": "h", "experiment_kind": "specialist",
         "family": "breakout", "params": {"writer": int(sys.argv[4]), "k": k}, "universe": "u",
         "code_hashes": {"x": "a"}, "data_fingerprints": {"panel": "f"}, "feature_version": "v1",
         "data_role": "SYNTHETIC", "data_window": {"from": "2019-01-01", "to": "2019-12-31"},
         "selection_rule": "s", "costs": {"fee": 0.002}, "protocol_id": pid, "evidence_class": "EXPLORATORY"}
    r.register_experiment(m)
print("done")
"""


def test_separate_processes_register_concurrently_without_losing_or_duplicating_records(tmp_path):
    r, pid = new_registry(tmp_path)
    procs = [subprocess.Popen([sys.executable, "-B", "-c", WRITER, os.path.join(ROOT, "research"), r.root, pid,
                               str(w), "12"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for w in range(4)]
    for p in procs:
        out, err = p.communicate(timeout=300)
        assert p.returncode == 0 and "done" in out, err
    v = r.view()
    ids = sorted(v.experiments)
    assert len(ids) == 48 and ids == [f"XR-{n:06d}" for n in range(1, 49)]
    assert len({e["candidate_key"] for e in v.experiments.values()}) == 48
    assert r.verify()["ok"]


def test_an_interrupted_write_fails_closed_and_recovery_is_idempotent(tmp_path):
    r, pid = new_registry(tmp_path)
    e = r.register_experiment(experiment(pid))
    open(r.path, "ab").write(b'{"kind":"experiment","exp_id":"XR-0000')      # a torn final record
    v = r.verify()
    assert not v["ok"] and "incomplete" in v["problems"][0]
    with pytest.raises(XR.RegistryIntegrityError):
        r.register_experiment(experiment(pid, params={"entry_n": 31, "exit_n": 10}))
    out = r.recover()
    assert out["recovered"] and os.path.exists(out["quarantined"])
    assert open(out["quarantined"], "rb").read().startswith(b'{"kind":"experiment"')   # kept, never deleted
    assert r.verify()["ok"] and r.view().entries[-1]["kind"] == "recovery"
    snapshot = open(r.path, "rb").read()
    assert r.recover()["recovered"] is False and open(r.path, "rb").read() == snapshot
    # a crash after the manifest was written but before its entry: the retry reuses it; a warning only
    m = experiment(pid, params={"entry_n": 45, "exit_n": 10})
    r._put(XR.MANIFESTS, m)
    assert r.verify()["ok"] and r.verify()["warnings"]
    again = r.register_experiment(m)
    assert again["exp_id"] == "XR-000002" and r.verify()["warnings"] == []
    # an outcome retried after an interruption is recognised, a different one refused
    r.record_outcome(e["exp_id"], "completed", {"x": 1})
    assert r.record_outcome(e["exp_id"], "completed", {"x": 1})["exp_id"] == e["exp_id"]
    with pytest.raises(XR.RegistryError, match="already has an outcome"):
        r.record_outcome(e["exp_id"], "completed", {"x": 2})


def test_an_interrupted_legacy_sync_resumes_without_duplicates(tmp_path, monkeypatch):
    srcs = sources(tmp_path)
    r = XR.Registry(str(tmp_path / "reg"), now_fn=Clock())
    r.init()
    real = XR.Registry._append
    calls = {"n": 0}

    def crash(self, v, items):
        calls["n"] += 1
        if calls["n"] == 6:
            raise KeyboardInterrupt("simulated interruption")
        return real(self, v, items)
    monkeypatch.setattr(XR.Registry, "_append", crash)
    with pytest.raises(KeyboardInterrupt):
        r.sync_legacy(srcs)
    monkeypatch.setattr(XR.Registry, "_append", real)
    assert 0 < r.population()["registered_experiments"] < 6
    r.sync_legacy(srcs)
    p = r.population()
    assert p["registered_experiments"] == 6 and p["completed"] == 6 and p["registered_hypotheses"] == 2
    origins = [(e["origin"]["source"], e["origin"]["line"]) for e in r.view().entries
               if isinstance(e.get("origin"), dict)]
    assert len(origins) == len(set(origins))                            # every legacy line imported exactly once
    assert r.verify()["ok"]


# ---------------------------------------------------------------------------------------------- 12 permits
def test_permits_are_issued_only_for_registered_experiments(tmp_path):
    r, pid = new_registry(tmp_path)
    with pytest.raises(XR.RegistryError, match="unregistered evaluation is refused"):
        r.issue_permit("XR-000001")
    e = r.register_experiment(experiment(pid))
    p = r.issue_permit(e["exp_id"])
    assert r.check_permit(p, e["candidate_key"])["exp_id"] == e["exp_id"]
    with pytest.raises(XR.RegistryError, match="another candidate"):
        r.check_permit(p, "0" * 64)
    with pytest.raises(XR.RegistryError, match="does not match"):
        r.check_permit(XR.Permit(p.root, p.exp_id, p.candidate_key, "1" * 64, "evaluate"))
    with pytest.raises(XR.RegistryError, match="not a permit of this registry"):
        r.check_permit({"exp_id": e["exp_id"]})
    with pytest.raises(XR.RegistryError, match="recompute"):
        r.issue_permit(e["exp_id"], "recompute")
    r.record_outcome(e["exp_id"], "completed", {"x": 1})
    with pytest.raises(XR.RegistryError, match="already has an outcome"):
        r.check_permit(p)
    assert r.check_permit(r.issue_permit(e["exp_id"], "recompute"))
    srcs = sources(tmp_path)
    r.sync_legacy(srcs)
    legacy = [x for x, v in r.view().experiments.items() if v["origin"] != "native"][0]
    with pytest.raises(XR.RegistryError, match="own register"):
        r.issue_permit(legacy, "recompute")


# ---------------------------------------------------------------------------------------------- 13-14 isolation
def test_the_registry_never_lives_in_the_app_outside_state_and_never_writes_its_sources(tmp_path):
    for bad in (os.path.join(ROOT, "research", "registry"), os.path.join(ROOT, "research", "shadow"), ROOT):
        with pytest.raises(XR.RegistryError, match="under state/"):
            XR.Registry(bad)
    assert XR.Registry(os.path.join(ROOT, "state", "anything")).root.startswith(os.path.join(ROOT, "state"))
    assert XR.DEFAULT_ROOT == os.path.join(ROOT, "state", "research_registry")
    src = open(os.path.join(ROOT, "research", "experiment_registry.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    writes = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "open"
              and len(n.args) > 1 and isinstance(n.args[1], ast.Constant) and set(str(n.args[1].value)) & set("wa+")]
    targets = sorted(ast.unparse(n.args[0]) for n in writes) if hasattr(ast, "unparse") else None
    if targets is not None:
        assert targets == ["self.path", "self.path"], targets       # only the registry file itself is opened to write


def test_the_module_imports_nothing_that_trades_connects_or_holds_credentials():
    src = open(os.path.join(ROOT, "research", "experiment_registry.py"), encoding="utf-8").read()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    assert mods <= {"__future__", "argparse", "json", "os", "re", "sys", "dataclasses", "datetime", "typing",
                    "core.research_engine.jobs"}, mods
    for word in ("requests", "urllib", "socket", "ccxt", "trade_execution", "paper_trader", "api_key", "secret",
                 "coinex", "market_intake", "paper_access", "core.stats", "subprocess"):
        assert word not in src, word
    users = []
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in ("tests", "state", "logs", "docs", "__pycache__", ".git")]
        for fn in files:
            if fn.endswith(".py") and fn != "experiment_registry.py":
                text = open(os.path.join(d, fn), encoding="utf-8", errors="replace").read()
                if "import experiment_registry" in text or "from experiment_registry" in text:
                    users.append(fn)
    # auto_explore: to accept its permits; research_assistant: to read evidence and record AI-proposal provenance;
    # forward_enrol (I8-lite): to lock forward studies, register their arms and check permits before every update
    assert sorted(users) == ["auto_explore.py", "forward_enrol.py", "research_assistant.py"]


def test_the_command_line_reports_and_refuses_with_exit_codes(tmp_path):
    srcs = sources(tmp_path)
    sf = str(tmp_path / "sources.json")
    json.dump(srcs, open(sf, "w", encoding="utf-8"))
    root = str(tmp_path / "reg")

    def cli(*args):
        res = subprocess.run([sys.executable, "-B", os.path.join(ROOT, "research", "experiment_registry.py"),
                              "--root", root, *args], cwd=ROOT, capture_output=True, text=True, timeout=120)
        return res.returncode, json.loads(res.stdout)
    assert cli("sync-legacy", "--sources-file", sf)[0] == XR.EXIT_REFUSED      # not initialised
    assert cli("init")[0] == 0
    code, doc = cli("sync-legacy", "--sources-file", sf)
    assert code == 0 and doc["imported_source_lines"]["a"] == 7
    code, doc = cli("population")
    assert code == 0 and doc["registered_experiments"] == 6
    cp = str(tmp_path / "cp.json")
    assert cli("checkpoint", "--out", cp)[0] == 0
    code, doc = cli("verify", "--checkpoint", cp)
    assert code == 0 and doc["ok"] and doc["checkpoints_checked"] == 1
    open(os.path.join(root, "registry.jsonl"), "ab").write(b"{")
    code, doc = cli("verify")
    assert code == XR.EXIT_PROBLEMS and not doc["ok"]
    assert cli("recover")[0] == 0 and cli("verify")[0] == 0
    code, doc = cli("status", "--sources-file", sf)
    assert code == 0 and doc["legacy_lines_not_yet_imported"] == {}
