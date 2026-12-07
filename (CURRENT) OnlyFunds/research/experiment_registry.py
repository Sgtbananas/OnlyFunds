"""Unified scientific experiment registry (I1). Research only: no orders, no keys, no network, no market data.

One append-only, hash-chained history for every experiment the research lifecycle runs, across universes, strategy
families, ensembles and parameter searches, plus the hypotheses, protocols, locked study plans and diagnostics they
belong to. Nothing is ever rewritten: a protocol change is a new protocol entry that applies only to experiments
registered after it, a failed or abandoned experiment stays in the history, and an evidence class is fixed when the
experiment is registered.

**Layout** (``state/research_registry/`` by default, gitignored):

- ``registry.jsonl``: one canonical JSON entry per line with ``seq`` and the SHA-256 of the previous line
  (``prev_sha256``), the scheme of ``core.research_engine.jobs`` and ``research/hypotheses.py``.
- ``manifests/<sha256>.json``: content-addressed, write-once manifests (code hashes, data fingerprints, feature
  version, time boundaries, parameters, selection rule, costs, protocol). The file name is the SHA-256 of its bytes.
- ``results/<sha256>.json``: content-addressed, write-once results of native experiments and diagnostics.
- ``quarantine/``: torn final records removed by ``recover`` (kept, never deleted).
- ``registry.lock``: the cross-process lock of ``core.research_engine.jobs.held_lock`` for every read-modify-write.

**Evidence classes** (fixed at registration; there is no entry kind that reclassifies an experiment):

- ``EXPLORATORY``: any synthetic or exploration data. The default for everything already examined.
- ``VALIDATION``: exploration-period data only inside a validation window declared in the experiment's protocol,
  and only on data fingerprints that no earlier experiment has used. Data once used can never become validation.
- ``CONFIRMATORY`` / ``FORWARD``: only data role ``NEW`` inside a locked study of the same class. A study is locked
  when it is registered (the registry's clock) and must declare ``observations_from`` at or after that moment, so no
  plan can be registered on observations that already exist. Each study carries its own cutoffs: P4's 2027 dates are
  a property of the P4 study, not a global rule.

Data roles: ``SYNTHETIC``; ``EXPLORATION`` (bars up to 2024-12-31, examined before); ``CONSUMED`` (2025-01-01 up to
a study's own lock: already-existing history, refused for every class); ``NEW`` (bars from a locked study's
``observations_from``).

**Trial accounting** (``population``) keeps raw structure apart: registered hypotheses, registered experiments,
attempted, completed, failed, abandoned and pending experiments, distinct candidates (family + parameters),
cross-universe and replicate dependencies, ensemble members, parameter searches and diagnostics. It computes no
effective number of independent trials: such an estimate must be declared in a protocol
(``effective_trials_method``) and applies only to experiments registered under it, never to past selections.

**Legacy evidence** is imported read-only by ``sync-legacy``: the two exploration registers (every trial as an
``EXPLORATORY`` experiment bound to the protocol in force when it was registered, its result referenced by the
SHA-256 the legacy register recorded) and the hypothesis register (hypotheses and their verdicts, which are not
experiments). The source files are only read. Every import records each source line's digest, and a sync marker
pins the source prefix, so a later rewrite of legacy history is detected and refused.

**Permits.** ``issue_permit`` returns a token for one registered native experiment; ``check_permit`` re-reads the
registry before an evaluation runs. Diagnostics are registered separately and can never hold an experiment permit, an
experiment outcome or a place in the selection population.

**AI proposals** (``record_ai_proposal``) keep the provenance of what the local research assistant suggested: model
identity, quantisation, runtime, device, prompt template, the registry head and evidence references it read, the
generation settings, the validation outcome and any rejection reasons. A proposal is an idea, never an experiment or a
hypothesis: it is counted on its own and never enters the trial accounting or the selection population. Every
evidence reference must name a registered experiment, hypothesis or earlier proposal, and the registry head it read
must be in this registry's history. Mock-model output is refused in the default registry. ``link_ai_proposal`` ties an
eligible recommendation to the experiment later registered for exactly that candidate.

**Integrity limits.** The hash chain and content addressing detect editing, reordering, deleting and torn writes. A
complete, consistent rewrite of the registry (recomputed chain, rewritten manifests) is NOT detectable from the
registry alone. ``checkpoint`` writes the head digest and prefix hash to a file outside the registry folder;
``verify --checkpoint`` then detects any rewrite of history up to that point, but only as far as the checkpoint file
itself is kept where whoever could rewrite the registry cannot also rewrite it (another disk, an offline copy, the
owner's records). A checkpoint on the same disk is tamper-evidence against accidents, not against a determined
attacker.

    python research/experiment_registry.py [--root DIR] init
    python research/experiment_registry.py [--root DIR] sync-legacy [--sources-file FILE]
    python research/experiment_registry.py [--root DIR] status | population | recover
    python research/experiment_registry.py [--root DIR] verify [--checkpoint FILE ...]
    python research/experiment_registry.py [--root DIR] checkpoint --out FILE
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timezone
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

from core.research_engine.jobs import (GENESIS, OutputExists, StoreBusy, canonical, digest_line,  # noqa: E402
                                       held_lock, iso, parse_iso, sha256_bytes, utcnow, write_once_bytes)

SCHEMA = "of2.experiment_registry.v1"
DEFAULT_ROOT = os.path.join(APP, "state", "research_registry")
REGISTRY_FILE, LOCK_FILE = "registry.jsonl", "registry.lock"
MANIFESTS, RESULTS, QUARANTINE = "manifests", "results", "quarantine"

EXPLORATORY, VALIDATION, CONFIRMATORY, FORWARD = "EXPLORATORY", "VALIDATION", "CONFIRMATORY", "FORWARD"
EVIDENCE_CLASSES = (EXPLORATORY, VALIDATION, CONFIRMATORY, FORWARD)
RANK = {EXPLORATORY: 0, VALIDATION: 1, CONFIRMATORY: 2, FORWARD: 2}
SYNTHETIC, EXPLORATION, CONSUMED, NEW = "SYNTHETIC", "EXPLORATION", "CONSUMED", "NEW"
DATA_ROLES = (SYNTHETIC, EXPLORATION, CONSUMED, NEW)
EXPLORATION_END = "2024-12-31"          # = core.research_engine.datasets.EXPLORATION_END (a test checks it)
EXPERIMENT_KINDS = ("specialist", "ensemble", "parameter_search", "baseline", "comparison")
OUTCOMES = ("completed", "failed", "abandoned")
PERMIT_PURPOSES = ("evaluate", "recompute")
ENTRY_KINDS = ("init", "protocol", "study", "experiment", "attempt", "outcome", "diagnostic", "diagnostic_result",
               "hypothesis", "hypothesis_result", "legacy_source", "recovery", "ai_proposal", "ai_proposal_link")
AI_TASKS = ("hypothesis", "review", "recommendation")
AI_OUTCOMES = ("accepted", "rejected", "eligible", "ineligible")
AI_BACKENDS = ("ollama", "mock")
PROPOSAL_ID = re.compile(r"AIP-[0-9a-f]{16}")
REQUIRED = {
    "protocol": ("schema", "kind", "name", "gates", "statistical_procedure", "multiplicity", "effective_trials_method",
                 "costs", "validation_windows", "approved_by", "approval_ref"),
    "study": ("schema", "kind", "evidence_class", "title", "candidates", "decision_rule", "horizon",
              "confidence_procedure", "observations_from", "data_source", "costs", "protocol_id"),
    "experiment": ("schema", "kind", "hypothesis", "experiment_kind", "family", "params", "universe", "code_hashes",
                   "data_fingerprints", "feature_version", "data_role", "data_window", "selection_rule", "costs",
                   "protocol_id", "evidence_class"),
    "diagnostic": ("schema", "kind", "purpose", "targets", "code_hashes", "data_fingerprints"),
    "ai_proposal": ("schema", "kind", "proposal_id", "task", "model", "quantization", "runtime", "device",
                    "template_version", "template_sha256", "input_evidence", "generation", "generated_utc",
                    "validation", "content"),
}
NULLABLE = {"protocol": {"effective_trials_method"}}     # declared "none" by a null, never by omission
EMPTY_OK = {"params", "validation_windows"}              # a baseline may have no parameters; no validation window
HEX64 = re.compile(r"[0-9a-f]{64}")

# The read-only legacy sources (paths prefixed "app:" are relative to the app folder).
DEFAULT_SOURCES = (
    {"name": "research_auto", "kind": "auto_explore_register", "path": "app:state/research_auto/register.jsonl",
     "universe": "25_coins"},
    {"name": "research_auto_top50", "kind": "auto_explore_register",
     "path": "app:state/research_auto_top50/register.jsonl", "universe": "top_50"},
    {"name": "hypotheses", "kind": "hypothesis_register", "path": "app:research/registry/hypotheses.jsonl"},
)
LEGACY_WINDOW = {"from": "2019-01-01", "to": EXPLORATION_END}
LEGACY_SELECTION = ("auto_explore v1 (legacy): base grid and seeded random draws, every spec registered before any "
                    "of them ran; gates over every registered trial of that register")
EXIT_OK, EXIT_PROBLEMS, EXIT_REFUSED = 0, 2, 15


class RegistryError(RuntimeError):
    """A refusal: the reason is in the message and nothing was written."""


class RegistryIntegrityError(RegistryError):
    """The registry or the evidence it references is incomplete, inconsistent or altered (fail-closed)."""

    def __init__(self, problems: List[str]):
        self.problems = list(problems)
        super().__init__("registry integrity check failed: " + "; ".join(self.problems[:5])
                         + (f" (+{len(self.problems) - 5} more)" if len(self.problems) > 5 else ""))


class SelectionRefused(RegistryError):
    """The selection population is not complete enough to select from."""


@dataclass(frozen=True)
class Permit:
    """Permission to evaluate one registered native experiment. Checked against the registry on disk every time."""
    root: str
    exp_id: str
    candidate_key: str
    entry_digest: str
    purpose: str


# ---------------------------------------------------------------------------------------------- small helpers
def candidate_key(family: str, params: Dict[str, Any]) -> str:
    """The same key as auto_explore's spec hash: SHA-256 of canonical {family, params}."""
    return sha256_bytes(canonical({"family": family, "params": params}).encode())


def portable(path: str) -> str:
    p = os.path.abspath(path)
    if p == APP or p.startswith(APP + os.sep):
        return "app:" + os.path.relpath(p, APP).replace(os.sep, "/")
    return p


def resolve(path: str) -> str:
    return os.path.join(APP, *path[4:].split("/")) if path.startswith("app:") else path


def as_datetime(value: Any, end: bool = False) -> Optional[datetime]:
    """A YYYY-MM-DD date (start of that UTC day, or its last instant with ``end``) or a timezone-aware ISO time."""
    if not isinstance(value, str):
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        try:
            d = date.fromisoformat(value)
        except ValueError:
            return None
        return datetime.combine(d, dtime.max if end else dtime.min, tzinfo=timezone.utc)
    return parse_iso(value)


def complete_lines(path: str, strip_cr: bool = False) -> Tuple[List[str], bytes]:
    """Complete lines only (a final line without a newline may still be being written by another process)."""
    with open(path, "rb") as f:
        raw = f.read()
    body = raw[:raw.rfind(b"\n") + 1] if b"\n" in raw else b""
    lines = body.decode("utf-8").split("\n")[:-1] if body else []
    return ([x.rstrip("\r") for x in lines] if strip_cr else lines), body


def check_chain(lines: List[str], label: str) -> List[str]:
    prev = GENESIS
    for i, line in enumerate(lines, 1):
        try:
            e = json.loads(line)
        except ValueError:
            return [f"{label} line {i}: not valid JSON"]
        if not isinstance(e, dict) or e.get("prev_sha256") != prev:
            return [f"{label} line {i}: chain broken"]
        prev = digest_line(line)
    return []


def validate_manifest(kind: str, m: Any, legacy: bool = False) -> None:
    if not isinstance(m, dict):
        raise RegistryError(f"a {kind} manifest must be a JSON object")
    if m.get("schema") != SCHEMA or m.get("kind") != kind:
        raise RegistryError(f"a {kind} manifest needs schema {SCHEMA} and kind '{kind}'")
    missing = [k for k in REQUIRED[kind] if k not in m]
    if missing:
        raise RegistryError(f"{kind} manifest is missing {missing}")
    allowed_null = set(NULLABLE.get(kind, ())) | (set(m.get("legacy_unrecorded") or ()) if legacy else set())
    empty = [k for k in REQUIRED[kind] if k not in allowed_null and k not in EMPTY_OK and m[k] in (None, "", {}, [])]
    if empty:
        raise RegistryError(f"{kind} manifest has empty required fields {empty}"
                            + ("" if legacy else " (declare every field; nothing may be left unrecorded)"))


# ---------------------------------------------------------------------------------------------- the view
class View:
    """Everything the registry says, rebuilt from the log and checked. ``problems`` empty means trustworthy."""

    def __init__(self):
        self.lines: List[str] = []
        self.entries: List[Dict[str, Any]] = []
        self.head, self.seq, self.torn = GENESIS, 0, b""
        self.problems: List[str] = []
        self.warnings: List[str] = []
        self.manifests: Dict[str, Dict[str, Any]] = {}
        self.protocols: Dict[str, Dict[str, Any]] = {}
        self.protocol_heads: Dict[str, str] = {}
        self.studies: Dict[str, Dict[str, Any]] = {}
        self.experiments: Dict[str, Dict[str, Any]] = {}
        self.exp_digest: Dict[str, str] = {}
        self.outcomes: Dict[str, Dict[str, Any]] = {}
        self.attempts: Dict[str, int] = {}
        self.diagnostics: Dict[str, Dict[str, Any]] = {}
        self.diag_results: Dict[str, Dict[str, Any]] = {}
        self.hypotheses: Dict[str, Dict[str, Any]] = {}
        self.hyp_results: Dict[str, Dict[str, Any]] = {}
        self.markers: Dict[str, Dict[str, Any]] = {}
        self.origins: Dict[Tuple[str, Any], str] = {}      # (source, line) -> source line digest
        self.legacy_trials: Dict[Tuple[str, str], str] = {}  # (source, legacy trial id) -> exp id
        self.fingerprint_rank: Dict[str, int] = {}          # data fingerprint -> lowest class rank that used it
        self.dup_keys: Dict[str, List[str]] = {}
        self.by_manifest: Dict[str, str] = {}
        self.sources: Dict[str, str] = {}                   # source name -> portable path
        self.proposals: Dict[str, Dict[str, Any]] = {}      # AI proposals (ideas, never experiments)
        self.proposal_links: Dict[str, Dict[str, Any]] = {}


def _dup_key(m: Dict[str, Any], ck: str, study_id: Optional[str]) -> str:
    return sha256_bytes(canonical([ck, m["universe"], sorted(m["data_fingerprints"].items()), m["protocol_id"],
                                   m["evidence_class"], study_id]).encode())


# ---------------------------------------------------------------------------------------------- the registry
class Registry:
    def __init__(self, root: Optional[str] = None, now_fn=None, lock_timeout: float = 30.0):
        self.root = os.path.abspath(root or DEFAULT_ROOT)
        if (self.root == APP or self.root.startswith(APP + os.sep)) \
                and not self.root.startswith(os.path.join(APP, "state") + os.sep):
            raise RegistryError("the registry folder must be under state/ or outside the app folder")
        self.path = os.path.join(self.root, REGISTRY_FILE)
        self.lock_path = os.path.join(self.root, LOCK_FILE)
        self.now_fn = now_fn or utcnow
        self.lock_timeout = lock_timeout

    # ------------------------------------------------------------------------------------------ reading
    def _file(self, folder: str, sha: str) -> str:
        return os.path.join(self.root, folder, sha + ".json")

    def _load_object(self, folder: str, sha: str, v: View, what: str) -> Optional[Dict[str, Any]]:
        path = self._file(folder, sha)
        if not HEX64.fullmatch(str(sha)):
            v.problems.append(f"{what}: invalid content address {sha!r}")
            return None
        if not os.path.exists(path):
            v.problems.append(f"{what}: {folder}/{sha}.json is missing")
            return None
        with open(path, "rb") as f:
            data = f.read()
        if sha256_bytes(data) != sha:
            v.problems.append(f"{what}: {folder}/{sha}.json does not match its content address (altered)")
            return None
        try:
            return json.loads(data)
        except ValueError:
            v.problems.append(f"{what}: {folder}/{sha}.json is not valid JSON")
            return None

    def _manifest(self, sha: str, v: View, what: str, kind: str) -> Optional[Dict[str, Any]]:
        if sha in v.manifests:
            return v.manifests[sha]
        m = self._load_object(MANIFESTS, sha, v, what)
        if m is not None and (m.get("kind") != kind or m.get("schema") != SCHEMA):
            v.problems.append(f"{what}: manifest {sha[:12]} is not a {kind} manifest")
            return None
        if m is not None:
            v.manifests[sha] = m
        return m

    def scan(self, check_legacy: bool = True) -> View:
        v = View()
        if not os.path.exists(self.path):
            return v
        with open(self.path, "rb") as f:
            raw = f.read()
        if raw and not raw.endswith(b"\n"):
            cut = raw.rfind(b"\n") + 1
            v.torn = raw[cut:]
            v.problems.append(f"{REGISTRY_FILE}: the final record is incomplete ({len(v.torn)} bytes; an interrupted "
                              "write). Run 'recover' to quarantine it")
            raw = raw[:cut]
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            v.problems.append(f"{REGISTRY_FILE}: not UTF-8")
            return v
        lines = text.split("\n")[:-1] if text else []
        prev = GENESIS
        for i, line in enumerate(lines, 1):
            try:
                e = json.loads(line)
            except ValueError:
                v.problems.append(f"{REGISTRY_FILE} line {i}: not valid JSON")
                return v
            if not isinstance(e, dict) or e.get("prev_sha256") != prev:
                v.problems.append(f"{REGISTRY_FILE} line {i}: chain broken (edited, reordered or deleted records)")
                return v
            if e.get("seq") != i or e.get("schema") != SCHEMA or e.get("kind") not in ENTRY_KINDS \
                    or canonical(e) != line:
                v.problems.append(f"{REGISTRY_FILE} line {i}: not a valid {SCHEMA} entry")
                return v
            if (i == 1) != (e["kind"] == "init"):
                v.problems.append(f"{REGISTRY_FILE} line {i}: the registry must start with exactly one init entry")
                return v
            prev = digest_line(line)
            v.lines.append(line)
            v.entries.append(e)
            self._index(e, prev, v)
        v.head, v.seq = prev, len(v.lines)
        self._check_files(v)
        if check_legacy:
            self._check_legacy(v)
        return v

    def _index(self, e: Dict[str, Any], digest: str, v: View) -> None:
        k, where = e["kind"], f"entry {e['seq']} ({e['kind']})"
        origin = e.get("origin")
        if isinstance(origin, dict) and "source" in origin:
            v.origins[(origin["source"], origin["line"])] = origin.get("line_digest")
            v.sources.setdefault(origin["source"], origin.get("path"))
        if k == "protocol":
            m = self._manifest(e["manifest_sha"], v, where, "protocol")
            if m is None:
                return
            name, amends = m["name"], m.get("amends")
            if v.protocol_heads.get(name) != amends:
                v.problems.append(f"{where}: protocol '{name}' does not amend its current head")
            v.protocols[e["protocol_id"]] = e
            v.protocol_heads[name] = e["protocol_id"]
        elif k == "study":
            if self._manifest(e["manifest_sha"], v, where, "study") is not None:
                v.studies[e["study_id"]] = e
        elif k == "experiment":
            m = self._manifest(e["manifest_sha"], v, where, "experiment")
            if m is None:
                return
            if e["exp_id"] in v.experiments or e["protocol_id"] not in v.protocols:
                v.problems.append(f"{where}: duplicate id or unknown protocol")
            for dep in e.get("depends_on") or []:
                if dep not in v.experiments:
                    v.problems.append(f"{where}: depends on unknown experiment {dep}")
            v.experiments[e["exp_id"]] = e
            v.exp_digest[e["exp_id"]] = digest
            v.by_manifest[e["manifest_sha"]] = e["exp_id"]
            v.dup_keys.setdefault(e["dup_key"], []).append(e["exp_id"])
            for fp in e["data_fingerprints"].values():
                v.fingerprint_rank[fp] = min(v.fingerprint_rank.get(fp, 9), RANK[e["evidence_class"]])
            if isinstance(origin, dict) and origin.get("trial_id"):
                v.legacy_trials[(origin["source"], origin["trial_id"])] = e["exp_id"]
        elif k == "attempt":
            if e["exp_id"] not in v.experiments:
                v.problems.append(f"{where}: attempt for unknown experiment")
            v.attempts[e["exp_id"]] = v.attempts.get(e["exp_id"], 0) + 1
        elif k == "outcome":
            if e["exp_id"] not in v.experiments or e["exp_id"] in v.outcomes:
                v.problems.append(f"{where}: outcome for an unknown experiment, or a second outcome")
            v.outcomes[e["exp_id"]] = e
        elif k == "diagnostic":
            if self._manifest(e["manifest_sha"], v, where, "diagnostic") is not None:
                v.diagnostics[e["diag_id"]] = e
        elif k == "diagnostic_result":
            if e["diag_id"] not in v.diagnostics or e["diag_id"] in v.diag_results:
                v.problems.append(f"{where}: result for an unknown diagnostic, or a second result")
            v.diag_results[e["diag_id"]] = e
        elif k == "hypothesis":
            v.hypotheses[e["hyp_id"]] = e
        elif k == "hypothesis_result":
            if e["hyp_id"] not in v.hypotheses:
                v.problems.append(f"{where}: result for an unknown hypothesis")
            v.hyp_results[e["hyp_id"]] = e
        elif k == "legacy_source":
            v.markers[e["source"]] = e
            v.sources[e["source"]] = e["path"]
        elif k == "ai_proposal":
            if self._manifest(e["manifest_sha"], v, where, "ai_proposal") is None:
                return
            if e["proposal_id"] in v.proposals:
                v.problems.append(f"{where}: duplicate AI proposal id {e['proposal_id']}")
            v.proposals[e["proposal_id"]] = e
        elif k == "ai_proposal_link":
            if e["proposal_id"] not in v.proposals or e["exp_id"] not in v.experiments \
                    or e["proposal_id"] in v.proposal_links:
                v.problems.append(f"{where}: link of an unknown proposal or experiment, or a second link")
            v.proposal_links[e["proposal_id"]] = e

    def _check_files(self, v: View) -> None:
        referenced = {MANIFESTS: set(v.manifests), RESULTS: set()}
        for e in list(v.outcomes.values()) + list(v.diag_results.values()):
            if e.get("result_sha"):
                referenced[RESULTS].add(e["result_sha"])
                self._load_object(RESULTS, e["result_sha"], v, f"entry {e['seq']} ({e['kind']})")
        for folder, refs in referenced.items():
            d = os.path.join(self.root, folder)
            if os.path.isdir(d):
                extra = [f for f in os.listdir(d) if f.endswith(".json") and f[:-5] not in refs]
                if extra:
                    v.warnings.append(f"{len(extra)} unreferenced file(s) in {folder}/ (written before an interrupted "
                                      "registration; harmless, content-addressed)")

    def _check_legacy(self, v: View) -> None:
        cache: Dict[str, List[str]] = {}
        for source, path in v.sources.items():
            if path is None:
                continue
            try:
                cache[source] = complete_lines(resolve(path), strip_cr=True)[0]
            except OSError:
                v.problems.append(f"legacy source {source}: {path} is missing or unreadable")
        for (source, line), d in v.origins.items():
            if source not in cache or not isinstance(line, int) or line < 1:
                continue
            lines = cache[source]
            if line > len(lines) or digest_line(lines[line - 1]) != d:
                v.problems.append(f"legacy source {source}: line {line} no longer matches what was imported "
                                  "(legacy history rewritten or truncated)")
        for source, mk in v.markers.items():
            lines = cache.get(source)
            if lines is None:
                continue
            if len(lines) < mk["lines"] or (mk["lines"] and digest_line(lines[mk["lines"] - 1]) != mk["head_digest"]) \
                    or sha256_bytes("".join(x + "\n" for x in lines[:mk["lines"]]).encode()) != mk["prefix_sha256"]:
                v.problems.append(f"legacy source {source}: its first {mk['lines']} lines changed since the last sync")
        for e in v.outcomes.values():
            ref = e.get("legacy_result")
            if ref:
                p = resolve(ref["path"])
                if not os.path.exists(p):
                    v.problems.append(f"{e['exp_id']}: legacy result {ref['path']} is missing")
                else:
                    with open(p, "rb") as f:
                        if sha256_bytes(f.read()) != ref["sha256"]:
                            v.problems.append(f"{e['exp_id']}: legacy result {ref['path']} was altered")
        for source, mk in v.markers.items():
            pf = mk.get("protocol_file")
            if pf:
                p = resolve(pf["path"])
                ok = os.path.exists(p) and sha256_bytes(open(p, "rb").read()) == pf["sha256"]
                if not ok:
                    v.problems.append(f"legacy source {source}: {pf['path']} is missing or changed")

    def view(self) -> View:
        v = self.scan()
        if v.problems:
            raise RegistryIntegrityError(v.problems)
        return v

    # ------------------------------------------------------------------------------------------ writing
    def _now(self) -> datetime:
        return self.now_fn()

    def _put(self, folder: str, obj: Any) -> str:
        data = (canonical(obj) + "\n").encode("utf-8")
        sha = sha256_bytes(data)
        path = self._file(folder, sha)
        try:
            write_once_bytes(path, data)
        except OutputExists:
            with open(path, "rb") as f:
                if f.read() != data:
                    raise RegistryIntegrityError([f"{folder}/{sha}.json exists with other content (altered)"])
        return sha

    def _append(self, v: View, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Append entries in one write (fsync). Updates ``v`` so the caller may append again under the same lock."""
        out, buf, prev, seq = [], [], v.head, v.seq
        stamp = iso(self._now())
        for item in items:
            seq += 1
            e = {**item, "schema": SCHEMA, "seq": seq, "prev_sha256": prev, "recorded_utc": stamp}
            line = canonical(e)
            buf.append(line + "\n")
            prev = digest_line(line)
            out.append(e)
        if buf:
            os.makedirs(self.root, exist_ok=True)
            with open(self.path, "ab") as f:
                f.write("".join(buf).encode("utf-8"))
                f.flush()
                os.fsync(f.fileno())
            for e, line in zip(out, buf):
                v.lines.append(line[:-1])
                v.entries.append(e)
                self._index(e, digest_line(line[:-1]), v)
            v.head, v.seq = prev, seq
        return out

    def _locked(self):
        os.makedirs(self.root, exist_ok=True)
        return held_lock(self.lock_path, self.lock_timeout)

    def init(self) -> Dict[str, Any]:
        with self._locked():
            v = self.view()
            if v.entries:
                return {"created": False, "seq": v.seq}
            self._append(v, [{"kind": "init", "registry_id": sha256_bytes(f"{self.root}|{iso(self._now())}".encode())}])
            return {"created": True, "seq": v.seq}

    def _ready(self) -> View:
        v = self.view()
        if not v.entries:
            raise RegistryError("the registry is not initialised (run 'init')")
        return v

    def register_protocol(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        """A new protocol line, or an amendment of the current head of an existing one (prospective only)."""
        validate_manifest("protocol", manifest)
        with self._locked():
            v = self._ready()
            return self._protocol(v, manifest)

    def _protocol(self, v: View, manifest: Dict[str, Any], origin: Optional[Dict[str, Any]] = None):
        name, amends = manifest["name"], manifest.get("amends")
        head = v.protocol_heads.get(name)
        if head != amends:
            raise RegistryError(f"protocol '{name}': " + ("a new protocol line cannot reuse an existing name; amend "
                                                          f"its current head {head}" if amends is None else
                                                          f"amends {amends}, but the current head is {head}"))
        sha = self._put(MANIFESTS, manifest)
        if sha in v.protocols:
            return v.protocols[sha]
        item = {"kind": "protocol", "protocol_id": sha, "manifest_sha": sha, "name": name, "amends": amends}
        if origin:
            item["origin"] = origin
        return self._append(v, [item])[0]

    def register_study(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        """Lock a forward or confirmatory study plan now. Its observations must start at or after the lock."""
        validate_manifest("study", manifest)
        cls = manifest["evidence_class"]
        if cls not in (FORWARD, CONFIRMATORY):
            raise RegistryError("a study is only for FORWARD or CONFIRMATORY evidence")
        if cls == CONFIRMATORY and not manifest.get("cutoffs"):
            raise RegistryError("a confirmatory study must declare its own cutoffs")
        obs = parse_iso(manifest["observations_from"])
        if obs is None:
            raise RegistryError("observations_from must be a timezone-aware ISO time")
        cands = manifest["candidates"]
        if not isinstance(cands, list) or not all(isinstance(c, str) and HEX64.fullmatch(c) for c in cands):
            raise RegistryError("candidates must be a non-empty list of candidate keys")
        with self._locked():
            v = self._ready()
            proto = v.protocols.get(manifest["protocol_id"], {})
            if v.protocol_heads.get(proto.get("name")) != manifest["protocol_id"]:
                raise RegistryError("the study's protocol is unknown or superseded")
            lock = self._now()
            if obs < lock:
                raise RegistryError(f"observations_from {manifest['observations_from']} is before the lock "
                                    f"({iso(lock)}): a plan cannot be registered on observations that already exist")
            sha = self._put(MANIFESTS, manifest)
            n = len(v.studies) + 1
            return self._append(v, [{"kind": "study", "study_id": f"XS-{n:06d}", "manifest_sha": sha,
                                     "evidence_class": cls, "lock_utc": iso(lock),
                                     "observations_from": iso(obs)}])[0]

    def _experiment_rules(self, v: View, m: Dict[str, Any], study_id: Optional[str]) -> None:
        cls, role, w = m["evidence_class"], m["data_role"], m["data_window"]
        if m["experiment_kind"] not in EXPERIMENT_KINDS:
            raise RegistryError(f"experiment_kind must be one of {EXPERIMENT_KINDS}")
        if cls not in EVIDENCE_CLASSES or role not in DATA_ROLES:
            raise RegistryError("unknown evidence class or data role")
        if not isinstance(m["data_fingerprints"], dict) or not all(isinstance(x, str) and x
                                                                   for x in m["data_fingerprints"].values()):
            raise RegistryError("data_fingerprints must map names to fingerprints")
        if not isinstance(w, dict) or set(w) != {"from", "to"}:
            raise RegistryError("data_window must be exactly {from, to}")
        start, end = as_datetime(w["from"]), as_datetime(w["to"], end=True)
        if start is None or end is None or start > end:
            raise RegistryError("data_window needs valid dates (from <= to)")
        proto = v.protocols.get(m["protocol_id"])
        if proto is None or v.protocol_heads.get(proto["name"]) != m["protocol_id"]:
            raise RegistryError("the protocol is unknown or superseded: experiments use the current protocol, and an "
                                "amendment never applies to experiments registered before it")
        if role == CONSUMED:
            raise RegistryError("CONSUMED data (already-existing history after 2024) is never used")
        if role == SYNTHETIC and cls != EXPLORATORY:
            raise RegistryError("synthetic data is exploratory only")
        if role == EXPLORATION:
            if end > as_datetime(EXPLORATION_END, end=True):
                raise RegistryError(f"EXPLORATION data ends on {EXPLORATION_END}")
            if cls not in (EXPLORATORY, VALIDATION):
                raise RegistryError("explored data can only be EXPLORATORY or VALIDATION evidence")
        if cls in (FORWARD, CONFIRMATORY) or role == NEW:
            st = v.studies.get(study_id or "")
            if role != NEW or st is None:
                raise RegistryError(f"{cls} evidence needs data role NEW and a locked study (none given or unknown)")
            sm = v.manifests[st["manifest_sha"]]
            if st["evidence_class"] != cls or sm["protocol_id"] != m["protocol_id"]:
                raise RegistryError("the experiment's class or protocol differs from its study")
            if start < parse_iso(st["observations_from"]):
                raise RegistryError(f"the data window starts before the study's observations_from "
                                    f"({st['observations_from']}); only observations after the lock count")
            if candidate_key(m["family"], m["params"]) not in sm["candidates"]:
                raise RegistryError("the candidate is not one of the study's frozen candidates")
        elif study_id is not None:
            raise RegistryError("only FORWARD and CONFIRMATORY experiments belong to a study")
        if cls == VALIDATION:
            pm = v.manifests[proto["manifest_sha"]]
            if not any(as_datetime(x.get("from")) and as_datetime(x.get("to"), end=True)
                       and as_datetime(x["from"]) <= start and end <= as_datetime(x["to"], end=True)
                       for x in pm["validation_windows"] if isinstance(x, dict)):
                raise RegistryError("VALIDATION data must lie inside a validation window declared in the protocol")
            used = [fp for fp in m["data_fingerprints"].values() if fp in v.fingerprint_rank]
            if used:
                raise RegistryError("VALIDATION needs data no earlier experiment has used; already used: "
                                    + ", ".join(x[:12] for x in used))
        for fp in m["data_fingerprints"].values():
            if fp in v.fingerprint_rank and RANK[cls] > v.fingerprint_rank[fp]:
                raise RegistryError(f"data {fp[:12]} was already used as {EVIDENCE_CLASSES[v.fingerprint_rank[fp]]} "
                                    "evidence and cannot be upgraded")

    def register_experiment(self, manifest: Dict[str, Any], study_id: Optional[str] = None,
                            depends_on: Tuple[str, ...] = (), replicate_of: Optional[str] = None) -> Dict[str, Any]:
        """Register one experiment before it runs. Repeating the identical registration returns the existing entry
        (safe after an interruption); a different registration of the same trial is refused unless it is declared
        a replicate."""
        validate_manifest("experiment", manifest)
        with self._locked():
            v = self._ready()
            return self._experiment(v, manifest, study_id, tuple(depends_on), replicate_of)

    def _experiment(self, v: View, m: Dict[str, Any], study_id, depends_on, replicate_of,
                    origin: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._experiment_rules(v, m, study_id)
        ck = candidate_key(m["family"], m["params"])
        sha = sha256_bytes((canonical(m) + "\n").encode("utf-8"))
        if sha in v.by_manifest:
            old = v.experiments[v.by_manifest[sha]]
            if old.get("study_id") == study_id and tuple(old.get("depends_on") or ()) == depends_on \
                    and old.get("replicate_of") == replicate_of:
                return old
            raise RegistryError("this manifest is already registered with other links")
        unknown = [d for d in depends_on if d not in v.experiments]
        if unknown:
            raise RegistryError(f"depends_on names unknown experiments {unknown}")
        if m["experiment_kind"] == "ensemble" and not depends_on:
            raise RegistryError("an ensemble experiment must name its member experiments in depends_on")
        key = _dup_key(m, ck, study_id)
        if key in v.dup_keys:
            if replicate_of not in v.dup_keys[key]:
                raise RegistryError(f"duplicate trial: {v.dup_keys[key][0]} already tests this candidate on the same "
                                    "universe, data, protocol and class (declare replicate_of to replicate it)")
        elif replicate_of is not None:
            raise RegistryError("replicate_of must name an experiment of the same trial")
        sha = self._put(MANIFESTS, m)
        n = len(v.experiments) + 1
        item = {"kind": "experiment", "exp_id": f"XR-{n:06d}", "manifest_sha": sha, "candidate_key": ck,
                "dup_key": key, "family": m["family"], "universe": m["universe"],
                "experiment_kind": m["experiment_kind"], "evidence_class": m["evidence_class"],
                "data_role": m["data_role"], "data_fingerprints": m["data_fingerprints"],
                "protocol_id": m["protocol_id"], "study_id": study_id, "depends_on": list(depends_on),
                "replicate_of": replicate_of, "search_id": m.get("search_id"), "origin": origin or "native"}
        return self._append(v, [item])[0]

    def register_diagnostic(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        """A diagnostic run: registered and kept, but never an experiment, never selectable, never promotable."""
        validate_manifest("diagnostic", manifest)
        with self._locked():
            v = self._ready()
            targets = manifest["targets"]
            if not isinstance(targets, list) or any(t not in v.experiments and t not in v.diagnostics for t in targets):
                raise RegistryError("a diagnostic's targets must be registered experiments or diagnostics")
            sha = self._put(MANIFESTS, manifest)
            n = len(v.diagnostics) + 1
            return self._append(v, [{"kind": "diagnostic", "diag_id": f"XD-{n:06d}", "manifest_sha": sha,
                                     "targets": targets}])[0]

    def record_diagnostic_result(self, diag_id: str, result: Any) -> Dict[str, Any]:
        with self._locked():
            v = self._ready()
            if diag_id not in v.diagnostics:
                raise RegistryError(f"{diag_id} is not a registered diagnostic")
            sha = self._put(RESULTS, result)
            old = v.diag_results.get(diag_id)
            if old:
                if old["result_sha"] == sha:
                    return old
                raise RegistryError(f"{diag_id} already has a result")
            return self._append(v, [{"kind": "diagnostic_result", "diag_id": diag_id, "result_sha": sha}])[0]

    # ------------------------------------------------------------------------------------------ AI proposals
    def record_ai_proposal(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        """Keep one AI proposal's provenance. It is an idea: never an experiment, a hypothesis or a trial."""
        validate_manifest("ai_proposal", manifest)
        m = manifest
        pid, task, val = m["proposal_id"], m["task"], m["validation"]
        if not isinstance(pid, str) or not PROPOSAL_ID.fullmatch(pid):
            raise RegistryError("proposal_id must look like AIP-<16 hex digits>")
        if task not in AI_TASKS:
            raise RegistryError(f"task must be one of {AI_TASKS}")
        if not isinstance(val, dict) or val.get("outcome") not in AI_OUTCOMES \
                or not isinstance(val.get("reasons"), list):
            raise RegistryError(f"validation needs an outcome in {AI_OUTCOMES} and a list of reasons")
        if val["outcome"] in ("rejected", "ineligible") and not val["reasons"]:
            raise RegistryError("a rejected or ineligible proposal needs its reasons")
        rt = m["runtime"]
        if not isinstance(rt, dict) or rt.get("backend") not in AI_BACKENDS:
            raise RegistryError(f"runtime.backend must be one of {AI_BACKENDS}")
        if rt["backend"] == "mock" and self.root == os.path.abspath(DEFAULT_ROOT):
            raise RegistryError("mock-model output is never recorded in the default registry")
        ev = m["input_evidence"]
        if not isinstance(ev, dict) or not HEX64.fullmatch(str(ev.get("registry_head"))) \
                or not isinstance(ev.get("refs"), list):
            raise RegistryError("input_evidence needs the registry head it read and a list of evidence references")
        with self._locked():
            v = self._ready()
            if ev["registry_head"] not in {digest_line(x) for x in v.lines}:
                raise RegistryError("input_evidence.registry_head is not in this registry's history")
            unknown = [r for r in ev["refs"] if r not in v.experiments and r not in v.hypotheses
                       and r not in v.proposals]
            if unknown:
                raise RegistryError(f"evidence references not in the registry: {unknown[:5]}")
            sha = sha256_bytes((canonical(m) + "\n").encode("utf-8"))
            old = v.proposals.get(pid)
            if old is not None:
                if old["manifest_sha"] == sha:
                    return old
                raise RegistryError(f"{pid} is already recorded with other content")
            sha = self._put(MANIFESTS, m)
            return self._append(v, [{"kind": "ai_proposal", "proposal_id": pid, "manifest_sha": sha, "task": task,
                                     "outcome": val["outcome"], "backend": rt["backend"],
                                     "candidate_key": m.get("candidate_key")}])[0]

    def link_ai_proposal(self, proposal_id: str, exp_id: str) -> Dict[str, Any]:
        """Tie an eligible AI recommendation to the native experiment later registered for exactly its candidate."""
        with self._locked():
            v = self._ready()
            p, e = v.proposals.get(proposal_id), v.experiments.get(exp_id)
            if p is None:
                raise RegistryError(f"{proposal_id} is not a recorded AI proposal")
            if e is None or e.get("origin") != "native":
                raise RegistryError(f"{exp_id} is not a registered native experiment")
            old = v.proposal_links.get(proposal_id)
            if old is not None:
                if old["exp_id"] == exp_id:
                    return old
                raise RegistryError(f"{proposal_id} is already linked to {old['exp_id']}")
            if p["task"] != "recommendation" or p["outcome"] != "eligible":
                raise RegistryError("only an eligible recommendation can be linked to an experiment")
            if e["seq"] < p["seq"] or e["candidate_key"] != p.get("candidate_key"):
                raise RegistryError("the experiment must be registered after the proposal, for the same candidate")
            return self._append(v, [{"kind": "ai_proposal_link", "proposal_id": proposal_id, "exp_id": exp_id}])[0]

    # ------------------------------------------------------------------------------------------ permits and outcomes
    def issue_permit(self, exp_id: str, purpose: str = "evaluate") -> Permit:
        if purpose not in PERMIT_PURPOSES:
            raise RegistryError(f"purpose must be one of {PERMIT_PURPOSES}")
        v = self._ready()
        if exp_id in v.diagnostics:
            raise RegistryError("a diagnostic cannot be evaluated as an experiment")
        e = v.experiments.get(exp_id)
        if e is None:
            raise RegistryError(f"{exp_id} is not a registered experiment: unregistered evaluation is refused")
        self._permit_state(v, e, purpose)
        return Permit(self.root, exp_id, e["candidate_key"], v.exp_digest[exp_id], purpose)

    @staticmethod
    def _permit_state(v: View, e: Dict[str, Any], purpose: str) -> None:
        if e.get("origin") != "native":
            raise RegistryError("a legacy experiment is evaluated only through its own register")
        out = v.outcomes.get(e["exp_id"])
        if purpose == "evaluate" and out is not None:
            raise RegistryError(f"{e['exp_id']} already has an outcome ({out['status']}); a recompute needs a "
                                "'recompute' permit")
        if purpose == "recompute" and (out is None or out["status"] != "completed"):
            raise RegistryError(f"{e['exp_id']} has no completed result to recompute")

    def check_permit(self, permit: Any, spec_hash: Optional[str] = None) -> Dict[str, Any]:
        """Refuse unless ``permit`` names a registered experiment exactly as recorded on disk now."""
        if not isinstance(permit, Permit) or os.path.abspath(permit.root) != self.root:
            raise RegistryError("not a permit of this registry: unregistered evaluation is refused")
        v = self._ready()
        e = v.experiments.get(permit.exp_id)
        if e is None or v.exp_digest[permit.exp_id] != permit.entry_digest \
                or e["candidate_key"] != permit.candidate_key:
            raise RegistryError("the permit does not match a registered experiment")
        if spec_hash is not None and spec_hash != e["candidate_key"]:
            raise RegistryError("the permit is for another candidate")
        self._permit_state(v, e, permit.purpose)
        return e

    def begin_attempt(self, permit: Permit) -> Dict[str, Any]:
        with self._locked():
            self.check_permit(permit)
            v = self._ready()
            n = v.attempts.get(permit.exp_id, 0) + 1
            return self._append(v, [{"kind": "attempt", "exp_id": permit.exp_id, "attempt": n}])[0]

    def record_outcome(self, exp_id: str, status: str, result: Any = None, reason: str = "") -> Dict[str, Any]:
        """The one terminal outcome of a native experiment. Repeating the identical outcome returns it."""
        if status not in OUTCOMES:
            raise RegistryError(f"status must be one of {OUTCOMES}")
        if status == "completed" and result is None:
            raise RegistryError("a completed experiment needs its result")
        if status != "completed" and not str(reason).strip():
            raise RegistryError("a failed or abandoned experiment needs a reason")
        with self._locked():
            v = self._ready()
            if exp_id in v.diagnostics:
                raise RegistryError("a diagnostic has no experiment outcome (use record_diagnostic_result)")
            e = v.experiments.get(exp_id)
            if e is None:
                raise RegistryError(f"{exp_id} is not a registered experiment")
            if e.get("origin") != "native":
                raise RegistryError("legacy outcomes come only from their own register (sync-legacy)")
            sha = self._put(RESULTS, result) if result is not None else None
            old = v.outcomes.get(exp_id)
            if old:
                if old["status"] == status and old.get("result_sha") == sha:
                    return old
                raise RegistryError(f"{exp_id} already has an outcome ({old['status']})")
            return self._append(v, [{"kind": "outcome", "exp_id": exp_id, "status": status, "result_sha": sha,
                                     "reason": str(reason)}])[0]

    # ------------------------------------------------------------------------------------------ legacy import
    @staticmethod
    def _read_source(src: Dict[str, Any]) -> Tuple[List[str], str]:
        path = resolve(src["path"])
        if not os.path.exists(path):
            raise RegistryError(f"legacy source {src['name']}: {src['path']} not found")
        lines, _ = complete_lines(path, strip_cr=src["kind"] == "hypothesis_register")
        problems = check_chain(lines, f"legacy source {src['name']}")
        if problems:
            raise RegistryError("; ".join(problems))
        return lines, path

    def sync_legacy(self, sources=None, chunk: int = 200) -> Dict[str, Any]:
        """Import new lines of the legacy registers (read-only). Safe to repeat and to resume after an interruption:
        what is already imported is recognised by the source line it came from."""
        sources = list(DEFAULT_SOURCES if sources is None else sources)
        read = {s["name"]: self._read_source(s) for s in sources}          # every chain checked before writing
        added: Dict[str, int] = {}
        with self._locked():
            v = self._ready()
            for src in sources:
                lines, path = read[src["name"]]
                items = []
                for i, line in enumerate(lines, 1):
                    if (src["name"], i) in v.origins:
                        continue
                    origin = {"source": src["name"], "path": portable(path), "line": i,
                              "line_digest": digest_line(line)}
                    items.extend(self._legacy_items(v, src, json.loads(line), origin, path, lines[:i - 1], items))
                    if len(items) >= chunk:
                        self._flush_legacy(v, items)
                        items = []
                self._flush_legacy(v, items)
                body = "".join(x + "\n" for x in lines)
                mk = v.markers.get(src["name"])
                if mk is None or mk["lines"] != len(lines):
                    marker = {"kind": "legacy_source", "source": src["name"], "source_kind": src["kind"],
                              "path": portable(path), "lines": len(lines),
                              "head_digest": digest_line(lines[-1]) if lines else GENESIS,
                              "prefix_sha256": sha256_bytes(body.encode())}
                    pf = os.path.join(os.path.dirname(path), "PROTOCOL.json")
                    if src["kind"] == "auto_explore_register" and os.path.exists(pf):
                        marker["protocol_file"] = {"path": portable(pf), "sha256": sha256_bytes(open(pf, "rb").read())}
                    self._append(v, [marker])
                added[src["name"]] = sum(1 for (s, n) in v.origins if s == src["name"] and isinstance(n, int) and n > 0)
        return {"imported_source_lines": added, "seq": v.seq}

    def _flush_legacy(self, v: View, items: List[Dict[str, Any]]) -> None:
        """Items are prepared dicts; experiments need ids assigned in order, so append one batch at a time."""
        batch: List[Dict[str, Any]] = []
        for it in items:
            if it.pop("_needs_id", False):
                self._append(v, batch)
                batch = []
                n = len(v.experiments) + 1
                it["exp_id"] = f"XR-{n:06d}"
                self._append(v, [it])
            else:
                batch.append(it)
        self._append(v, batch)

    def _legacy_items(self, v: View, src, e: Dict[str, Any], origin, path, before, pending) -> List[Dict[str, Any]]:
        name, kind = src["name"], e.get("kind")
        if src["kind"] == "hypothesis_register":
            hid = f"{name}:{e.get('id')}"
            legacy = {k: val for k, val in e.items() if k != "prev_sha256"}
            if kind == "hypothesis":
                return [{"kind": "hypothesis", "hyp_id": hid, "legacy_entry": legacy, "origin": origin}]
            if kind == "result":
                known = hid in v.hypotheses or any(p.get("hyp_id") == hid and p["kind"] == "hypothesis"
                                                   for p in pending)
                if not known:
                    raise RegistryError(f"legacy source {name} line {origin['line']}: result for unknown {hid}")
                return [{"kind": "hypothesis_result", "hyp_id": hid, "verdict": e.get("verdict"),
                         "legacy_entry": legacy, "origin": origin}]
            raise RegistryError(f"legacy source {name} line {origin['line']}: unknown kind {kind!r}")
        # an auto_explore register
        self._flush_legacy(v, pending)        # protocols and trial ids must be visible in order
        pending.clear()
        pname = f"legacy:{name}"
        if kind == "amendment":
            prior = sum(1 for x in before if json.loads(x).get("kind") == "trial")
            head = v.protocol_heads.get(pname)
            if head is None:
                self._legacy_protocol(v, src, path)
                head = v.protocol_heads[pname]
            base = v.manifests[v.protocols[head]["manifest_sha"]]
            m = {**base, "gates": e["gates"], "amends": head, "approved_by": e.get("by") or "not recorded",
                 "approval_ref": f"{name} register line {origin['line']}", "legacy_reason": e.get("reason"),
                 "legacy_amended_utc": e.get("amended_utc"), "legacy_previous_gates": e.get("previous"),
                 "legacy_reports_applied_to": f"every trial of the register, including the {prior} registered before "
                                              "this amendment (a recorded fact of the legacy reports; this registry "
                                              "binds each trial to the protocol in force when it was registered)"}
            self._protocol(v, m, origin)
            return []
        if kind == "trial":
            if v.protocol_heads.get(pname) is None:
                self._legacy_protocol(v, src, path)
            ck = candidate_key(e["family"], e["params"])
            if ck != e.get("spec_hash"):
                raise RegistryError(f"legacy source {name} line {origin['line']}: spec hash does not match its "
                                    "family and parameters")
            fps = {"panel": e["panel_fingerprint"]}
            rp = os.path.join(os.path.dirname(path), "trials", f"{e['trial_id']}.json")
            if os.path.exists(rp):
                try:
                    p4 = json.load(open(rp, encoding="utf-8")).get("panel_4h_fingerprint")
                except ValueError:
                    p4 = None
                if p4:
                    fps["panel_4h"] = p4
            m = {"schema": SCHEMA, "kind": "experiment", "legacy": True,
                 "hypothesis": f"legacy trial {e['trial_id']} of {name}", "experiment_kind": "specialist",
                 "family": e["family"], "params": e["params"], "universe": src.get("universe") or name,
                 "code_hashes": None, "data_fingerprints": fps, "feature_version": None,
                 "data_role": EXPLORATION, "data_window": dict(LEGACY_WINDOW), "selection_rule": LEGACY_SELECTION,
                 "costs": None, "protocol_id": v.protocol_heads[pname], "evidence_class": EXPLORATORY,
                 "legacy_unrecorded": ["code_hashes", "feature_version", "costs"], "legacy_source": name,
                 "legacy_trial_id": e["trial_id"], "legacy_cycle": e.get("cycle"),
                 "legacy_registered_utc": e.get("registered_utc"), "legacy_protocol_sha256": e.get("protocol_sha256"),
                 "legacy_note": "evaluation windows DEV 2019-01-01..2022-12-31 and VAL 2023-01-01..2024-12-31; "
                                "indicator warm-up reads earlier bars"}
            validate_manifest("experiment", m, legacy=True)
            self._experiment_rules(v, m, None)
            sha = self._put(MANIFESTS, m)
            return [{"kind": "experiment", "_needs_id": True, "manifest_sha": sha, "candidate_key": ck,
                     "dup_key": _dup_key(m, ck, None) + ":" + name + ":" + e["trial_id"], "family": m["family"],
                     "universe": m["universe"], "experiment_kind": "specialist", "evidence_class": EXPLORATORY,
                     "data_role": EXPLORATION, "data_fingerprints": fps, "protocol_id": m["protocol_id"],
                     "study_id": None, "depends_on": [], "replicate_of": None, "search_id": None,
                     "origin": {**origin, "trial_id": e["trial_id"]}}]
        if kind == "result":
            exp_id = v.legacy_trials.get((name, e.get("trial_id")))
            if exp_id is None:
                raise RegistryError(f"legacy source {name} line {origin['line']}: result for an unknown trial")
            rp = os.path.join(os.path.dirname(path), "trials", f"{e['trial_id']}.json")
            if not os.path.exists(rp) or sha256_bytes(open(rp, "rb").read()) != e.get("result_sha256"):
                raise RegistryError(f"legacy source {name}: result file of {e.get('trial_id')} is missing or altered")
            return [{"kind": "outcome", "exp_id": exp_id, "status": "completed", "result_sha": None,
                     "legacy_result": {"path": portable(rp), "sha256": e["result_sha256"]}, "reason": "",
                     "origin": origin}]
        raise RegistryError(f"legacy source {name} line {origin['line']}: unknown kind {kind!r}")

    def _legacy_protocol(self, v: View, src, path) -> None:
        pf = os.path.join(os.path.dirname(path), "PROTOCOL.json")
        if not os.path.exists(pf):
            raise RegistryError(f"legacy source {src['name']}: PROTOCOL.json not found next to the register")
        raw = open(pf, "rb").read()
        proto = json.loads(raw)
        m = {"schema": SCHEMA, "kind": "protocol", "name": f"legacy:{src['name']}", "gates": proto.get("gates"),
             "statistical_procedure": "auto_explore v1 (legacy): deflated Sharpe over every trial of its own register; "
                                      "Holm over DEV-gate passers on VAL; check-half coins net R > 0",
             "multiplicity": "per register (the two universe registers were never pooled)",
             "effective_trials_method": None, "costs": proto.get("costs") or "as in the legacy PROTOCOL.json",
             "validation_windows": [], "approved_by": "legacy protocol (pinned PROTOCOL.json)",
             "approval_ref": portable(pf), "legacy_protocol_file_sha256": sha256_bytes(raw)}
        self._protocol(v, m, {"source": src["name"], "path": portable(path), "line": 0,
                              "line_digest": sha256_bytes(raw), "file": "PROTOCOL.json"})

    # ------------------------------------------------------------------------------------------ recovery, checkpoints
    def recover(self) -> Dict[str, Any]:
        """Quarantine an incomplete final record left by an interrupted write, and log that. Safe to repeat."""
        with self._locked():
            if not os.path.exists(self.path):
                return {"recovered": False}
            with open(self.path, "rb") as f:
                raw = f.read()
            if not raw or raw.endswith(b"\n"):
                v = self.view()
                return {"recovered": False, "seq": v.seq}
            cut = raw.rfind(b"\n") + 1
            torn = raw[cut:]
            sha = sha256_bytes(torn)
            qpath = os.path.join(self.root, QUARANTINE, f"torn-{sha}.bin")
            try:
                write_once_bytes(qpath, torn)
            except OutputExists:
                pass
            with open(self.path, "r+b") as f:
                f.truncate(cut)
                f.flush()
                os.fsync(f.fileno())
            v = self.view()
            if not v.entries:
                self._append(v, [{"kind": "init", "registry_id": sha256_bytes(f"{self.root}|recovered".encode())}])
            self._append(v, [{"kind": "recovery", "quarantined_sha256": sha, "bytes": len(torn),
                              "file": f"{QUARANTINE}/torn-{sha}.bin"}])
            return {"recovered": True, "quarantined": qpath, "bytes": len(torn), "seq": v.seq}

    def write_checkpoint(self, out_path: str) -> Dict[str, Any]:
        out = os.path.abspath(out_path)
        if out == self.root or out.startswith(self.root + os.sep):
            raise RegistryError("an external checkpoint must be written outside the registry folder")
        v = self._ready()
        doc = {"schema": SCHEMA, "kind": "registry_checkpoint", "registry_root": self.root, "seq": v.seq,
               "head_digest": v.head, "prefix_sha256": sha256_bytes("".join(x + "\n" for x in v.lines).encode()),
               "written_utc": iso(self._now()),
               "meaning": "detects any rewrite of the first seq entries, as long as this file itself is kept where "
                          "whoever could rewrite the registry cannot also rewrite it"}
        write_once_bytes(out, (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode("utf-8"))
        return doc

    def verify(self, checkpoints=()) -> Dict[str, Any]:
        v = self.scan()
        for cp in checkpoints:
            try:
                doc = json.load(open(cp, encoding="utf-8"))
                n = int(doc["seq"])
            except (OSError, ValueError, KeyError, TypeError):
                v.problems.append(f"checkpoint {cp}: unreadable")
                continue
            if n > len(v.lines) or (n and digest_line(v.lines[n - 1]) != doc.get("head_digest")) \
                    or sha256_bytes("".join(x + "\n" for x in v.lines[:n]).encode()) != doc.get("prefix_sha256"):
                v.problems.append(f"external checkpoint {cp}: the registry's first {n} entries differ from the "
                                  "checkpoint (history rewritten or truncated)")
        return {"ok": not v.problems, "problems": v.problems, "warnings": v.warnings, "entries": v.seq,
                "head": v.head, "experiments": len(v.experiments), "diagnostics": len(v.diagnostics),
                "checkpoints_checked": len(checkpoints)}

    # ------------------------------------------------------------------------------------------ accounting
    def unsynced(self, v: View, sources=None) -> Dict[str, int]:
        out = {}
        for src in (DEFAULT_SOURCES if sources is None else sources):
            path = resolve(src["path"])
            n = len(complete_lines(path, strip_cr=True)[0]) if os.path.exists(path) else 0
            done = v.markers.get(src["name"], {}).get("lines", 0)
            if n != done:
                out[src["name"]] = n - done
        return out

    def population(self) -> Dict[str, Any]:
        v = self.view()
        exps = v.experiments
        status = {s: sum(1 for o in v.outcomes.values() if o["status"] == s) for s in OUTCOMES}
        by = {}
        for field in ("universe", "family", "evidence_class", "experiment_kind"):
            counts: Dict[str, int] = {}
            for e in exps.values():
                counts[str(e[field])] = counts.get(str(e[field]), 0) + 1
            by[field] = dict(sorted(counts.items()))
        cands: Dict[str, int] = {}
        for e in exps.values():
            cands[e["candidate_key"]] = cands.get(e["candidate_key"], 0) + 1
        origin = {"native": sum(1 for e in exps.values() if e["origin"] == "native")}
        for e in exps.values():
            if isinstance(e["origin"], dict):
                origin[e["origin"]["source"]] = origin.get(e["origin"]["source"], 0) + 1
        verdicts: Dict[str, int] = {}
        for r in v.hyp_results.values():
            verdicts[str(r.get("verdict"))] = verdicts.get(str(r.get("verdict")), 0) + 1
        searches = {e["search_id"] for e in exps.values() if e.get("search_id")}
        return {
            "registered_hypotheses": len(v.hypotheses),
            "hypotheses_with_a_result": len(v.hyp_results), "hypothesis_verdicts": dict(sorted(verdicts.items())),
            "hypotheses_without_a_result": sorted(h for h in v.hypotheses if h not in v.hyp_results),
            "registered_experiments": len(exps),
            "attempted_experiments": sum(1 for x in exps if x in v.attempts or x in v.outcomes),
            "completed": status["completed"], "failed": status["failed"], "abandoned": status["abandoned"],
            "pending": sum(1 for x in exps if x not in v.outcomes),
            "distinct_candidates": len(cands),
            "dependencies": {
                "candidates_tested_more_than_once": sum(1 for c in cands.values() if c > 1),
                "experiments_sharing_a_candidate": sum(c for c in cands.values() if c > 1),
                "replicates": sum(1 for e in exps.values() if e.get("replicate_of")),
                "experiments_with_members": sum(1 for e in exps.values() if e.get("depends_on")),
                "parameter_searches": len(searches)},
            "diagnostics": len(v.diagnostics),
            "by": by, "by_origin": dict(sorted(origin.items())),
            "effective_independent_trials": None,
            "effective_trials_note": "raw structure only. No effective number of independent trials is computed here: "
                                     "an estimate must be declared in a protocol (effective_trials_method) and applies "
                                     "only to experiments registered under it, never to past selections. The legacy "
                                     "registers' own reports keep the counts they used (per register, never pooled)",
            "legacy_hypothesis_lines": "a hypothesis register line is a hypothesis or a verdict; hypotheses are not "
                                       "counted as evaluated experiments",
            "ai_proposals": self._proposal_counts(v),
        }

    @staticmethod
    def _proposal_counts(v: View) -> Dict[str, Any]:
        def count(field):
            out: Dict[str, int] = {}
            for p in v.proposals.values():
                out[str(p[field])] = out.get(str(p[field]), 0) + 1
            return dict(sorted(out.items()))
        return {"recorded": len(v.proposals), "by_task": count("task"), "by_outcome": count("outcome"),
                "by_backend": count("backend"), "linked_to_experiments": len(v.proposal_links),
                "note": "AI proposals are ideas, not experiments or hypotheses; they are never counted as trials"}

    def selection_population(self, sources=None) -> Dict[str, Any]:
        """The experiments a selection may consider. Refused while any legacy register has lines not yet imported,
        or any registered experiment has no terminal outcome. Diagnostics are never part of it, and neither are the
        experiments of a locked FORWARD or CONFIRMATORY study: they are judged only by their own study's decision
        rule, so they are counted apart and an open study never blocks a selection."""
        v = self.view()
        behind = self.unsynced(v, sources)
        if behind:
            raise SelectionRefused(f"legacy registers not fully synchronised ({behind}); run sync-legacy first")
        studied = {x for x, e in v.experiments.items() if e.get("study_id")}
        pending = sorted(x for x in v.experiments if x not in v.outcomes and x not in studied)
        if pending:
            raise SelectionRefused(f"{len(pending)} registered experiment(s) have no outcome yet (e.g. {pending[:3]}); "
                                   "finish or abandon them first")
        outcomes = {x: o for x, o in v.outcomes.items() if x not in studied}
        eligible = sorted(x for x, o in outcomes.items() if o["status"] == "completed")
        return {"eligible": eligible, "failed_or_abandoned": len(outcomes) - len(eligible),
                "registered_experiments": len(v.experiments), "diagnostics_excluded": len(v.diagnostics),
                "study_experiments_excluded": len(studied)}

    def status(self, sources=None) -> Dict[str, Any]:
        v = self.scan()
        doc = {"root": self.root, "entries": v.seq, "head": v.head, "problems": v.problems, "warnings": v.warnings,
               "experiments": len(v.experiments), "diagnostics": len(v.diagnostics),
               "hypotheses": len(v.hypotheses), "studies": len(v.studies), "ai_proposals": len(v.proposals),
               "protocol_heads": dict(sorted(v.protocol_heads.items()))}
        try:
            doc["legacy_lines_not_yet_imported"] = self.unsynced(v, sources)
        except OSError as e:
            doc["legacy_lines_not_yet_imported"] = f"unreadable ({e})"
        return doc


# ---------------------------------------------------------------------------------------------- command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="experiment_registry", description="Unified experiment registry (research only)")
    ap.add_argument("--root", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    sy = sub.add_parser("sync-legacy")
    sy.add_argument("--sources-file", default=None, help="JSON list of sources (default: the three legacy registers)")
    st = sub.add_parser("status")
    st.add_argument("--sources-file", default=None)
    sub.add_parser("population")
    sub.add_parser("recover")
    ve = sub.add_parser("verify")
    ve.add_argument("--checkpoint", action="append", default=[])
    cp = sub.add_parser("checkpoint")
    cp.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    def sources():
        if getattr(a, "sources_file", None):
            with open(a.sources_file, encoding="utf-8") as f:
                return json.load(f)
        return None
    try:
        reg = Registry(a.root)
        if a.cmd == "init":
            doc = reg.init()
        elif a.cmd == "sync-legacy":
            doc = reg.sync_legacy(sources())
        elif a.cmd == "status":
            doc = reg.status(sources())
        elif a.cmd == "population":
            doc = reg.population()
        elif a.cmd == "recover":
            doc = reg.recover()
        elif a.cmd == "checkpoint":
            doc = reg.write_checkpoint(a.out)
        else:
            doc = reg.verify(a.checkpoint)
            print(json.dumps(doc, indent=1, sort_keys=True))
            return EXIT_OK if doc["ok"] else EXIT_PROBLEMS
        print(json.dumps(doc, indent=1, sort_keys=True))
        return EXIT_OK
    except RegistryIntegrityError as e:
        print(json.dumps({"status": "REFUSED", "reason": str(e), "problems": e.problems}, indent=1))
        return EXIT_PROBLEMS
    except (RegistryError, StoreBusy, OutputExists) as e:
        print(json.dumps({"status": "REFUSED", "reason": str(e) or e.__class__.__name__}, indent=1))
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
