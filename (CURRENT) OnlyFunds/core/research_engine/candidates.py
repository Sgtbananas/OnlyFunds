"""Synthetic candidate register (RL3 synthetic-preparation slice): pre-registration and trial counting.

**Scope:**
- **Accepts:** small batches of explicitly supplied synthetic test candidate specs.
- **Does not generate:** how candidates will be generated is decision D-21, still pending.
- **Separate register:** it does not read or write ``research/hypotheses.py`` or its register (pending D-24), and
  no real or confirmatory data rule changes.

**Storage:** ``<engine root>/candidates/register.jsonl``, append-only and hash-chained (RL0's scheme), with a store
lock. Trial ids are ``SYN-000001``, ``SYN-000002`` and so on, so they can never be confused with the main register's
ids.

**Rules:**
1. **Families:** a spec names one of a fixed set of test families (``FAMILIES``), with exactly that family's
   parameters, types and ranges. The families are a vocabulary for exercising the pipeline on synthetic data, not a
   strategy library.
2. **Synthetic only:** the dataset must be an RL1 dataset with the SYNTHETIC role, and the purpose must be one RL1
   allows for synthetic data (``pipeline_test`` / ``development``). The dataset fingerprint is pinned when the trial
   is registered, and a result must come from exactly that data.
3. **Hashing:** a spec is canonicalised (parameter order ignored, integer and float fields normalised, rule text
   whitespace collapsed). The spec hash covers family, parameters, dataset id, purpose and decision rule. The
   statement wording is not hashed, so rewording cannot hide a repeat.
4. **Deduplication:**
   - a duplicate inside one batch refuses the whole batch;
   - a spec already registered is refused unless it carries an explicit ``retest_reason``; it is then registered as
     a new trial that points at the original (``retest_of``) and counts as a trial;
   - a reason on a spec that is not a repeat is refused.
5. **Recorded before execution:** a batch is written in one append before anything runs. ``start_trial`` refuses
   unknown trials and clocks earlier than the registration. ``record_result`` refuses trials that were never started,
   second results, and results from data other than the pinned fingerprint.
6. **Restarts are idempotent:**
   - re-registering a batch id with identical content returns the existing trials and writes nothing; different
     content under the same batch id is refused;
   - re-starting a started, unfinished trial returns it without a new event.
7. **Trial population for RL2:** ``population_kwargs`` returns the arguments for
   ``core.stats.dsr.TrialPopulation``. It covers every trial ever registered (cumulative, retests included) and
   refuses while any trial lacks a result, so no trial can be left out. N and the Sharpe ratios come from the same
   trials, and all trials must share one bar interval.
8. **No evidence:** every trial and result is marked ineligible for confirmatory evidence and for claims, because
   the data is synthetic.

This module does not import ``core.stats`` (RL2 is not wired into engine code yet). The research training step
(RL4) is where the two are joined.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
from typing import Any, Dict, List, Optional

from core.research_engine import datasets as D
from core.research_engine import datasource as DS
from core.research_engine import orchestrator as O
from core.research_engine.jobs import GENESIS, canonical, digest_line, held_lock, iso, parse_iso, sha256_bytes, utcnow

CANDIDATES_DIR = "candidates"
REGISTER_FILE = "register.jsonl"
LOCK_FILE = "register.lock"
SCHEMA_VERSION = 1
MAX_SPECS_PER_BATCH = 20
MIN_RETEST_REASON = 10
TRIAL_PREFIX = "SYN-"
BATCH_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,60}$")
EVENT_TYPES = ("BATCH_REGISTERED", "TRIAL_REGISTERED", "TRIAL_STARTED", "TRIAL_RESULT")
MS_PER_YEAR = 365 * 86_400_000

# A fixed vocabulary of synthetic TEST families: name -> {param: (type, min, max)}. Not a strategy library.
FAMILIES: Dict[str, Dict[str, tuple]] = {
    "momentum_sign": {"lookback": ("int", 1, 500)},
    "mean_reversion_z": {"lookback": ("int", 2, 500), "z_entry": ("float", 0.1, 5.0)},
    "breakout": {"lookback": ("int", 2, 500)},
    "random_control": {"p_entry": ("float", 0.0001, 0.5), "seed": ("int", 0, 2 ** 31 - 1)},
}
SPEC_KEYS = {"family", "params", "dataset_id", "purpose", "decision_rule", "statement"}
OPTIONAL_KEYS = {"retest_reason"}


class CandidateError(ValueError):
    """Base class: every refusal says why; a refused batch writes nothing."""


class SpecInvalid(CandidateError):
    pass


class NotSynthetic(CandidateError):
    pass


class DuplicateSpec(CandidateError):
    pass


class BatchConflict(CandidateError):
    pass


class TrialStateError(CandidateError):
    pass


class PopulationIncomplete(CandidateError):
    pass


class RegisterIntegrityError(CandidateError):
    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def _text(v, what, limit) -> str:
    if not isinstance(v, str) or not v.strip():
        raise SpecInvalid(f"{what} must be non-empty text")
    t = " ".join(v.split())
    if len(t) > limit:
        raise SpecInvalid(f"{what} is longer than {limit} characters")
    return t


def normalise_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Validated canonical form of one spec (without dataset checks)."""
    if not isinstance(spec, dict):
        raise SpecInvalid("a spec must be a JSON object")
    keys = set(spec)
    if not SPEC_KEYS <= keys or keys - SPEC_KEYS - OPTIONAL_KEYS:
        raise SpecInvalid(f"a spec needs exactly {sorted(SPEC_KEYS)} (optional: {sorted(OPTIONAL_KEYS)})")
    fam = spec["family"]
    if not isinstance(fam, str) or fam.strip().lower() not in FAMILIES:
        raise SpecInvalid(f"family must be one of {sorted(FAMILIES)}")
    fam = fam.strip().lower()
    schema = FAMILIES[fam]
    params = spec["params"]
    if not isinstance(params, dict) or set(params) != set(schema):
        raise SpecInvalid(f"{fam} needs exactly the parameters {sorted(schema)}")
    norm = {}
    for k, (typ, lo, hi) in schema.items():
        v = params[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise SpecInvalid(f"{fam}.{k} must be a finite number")
        if typ == "int":
            if isinstance(v, float) and not v.is_integer():
                raise SpecInvalid(f"{fam}.{k} must be a whole number")
            v = int(v)
        else:
            v = float(v)
        if not lo <= v <= hi:
            raise SpecInvalid(f"{fam}.{k} must be between {lo} and {hi}")
        norm[k] = v
    purpose = spec["purpose"]
    if purpose not in D.ROLE_PURPOSES[D.SYNTHETIC]:
        raise NotSynthetic(f"purpose {purpose!r} is not allowed for synthetic data "
                           f"(allowed: {list(D.ROLE_PURPOSES[D.SYNTHETIC])}); {D.SYNTHETIC_EVIDENCE}")
    if not isinstance(spec["dataset_id"], str) or not D.DATASET_ID_RE.match(spec["dataset_id"]):
        raise NotSynthetic("dataset_id must name an RL1 synthetic dataset ('synthetic.<name>')")
    out = {"family": fam, "params": dict(sorted(norm.items())), "dataset_id": spec["dataset_id"], "purpose": purpose,
           "decision_rule": _text(spec["decision_rule"], "decision_rule", 500),
           "statement": _text(spec["statement"], "statement", 1000)}
    if "retest_reason" in spec:
        out["retest_reason"] = _text(spec["retest_reason"], "retest_reason", 500)
        if len(out["retest_reason"]) < MIN_RETEST_REASON:
            raise SpecInvalid(f"retest_reason must explain the retest (at least {MIN_RETEST_REASON} characters)")
    return out


def spec_hash(norm: Dict[str, Any]) -> str:
    body = {k: norm[k] for k in ("family", "params", "dataset_id", "purpose", "decision_rule")}
    return sha256_bytes(canonical(body).encode())


# ------------------------------------------------------------------------------------- register
class CandidateRegister:
    def __init__(self, engine_root: Optional[str] = None, lock_timeout: float = 30.0):
        self.engine_root = os.path.abspath(engine_root or O.default_root())
        self.dir = os.path.join(self.engine_root, CANDIDATES_DIR)
        self.path = os.path.join(self.dir, REGISTER_FILE)
        self.lock_path = os.path.join(self.dir, LOCK_FILE)
        self.lock_timeout = lock_timeout
        self.datasets = D.DatasetStore(self.engine_root)

    # ----- reading and replay
    def _read(self):
        if not os.path.lexists(self.path):
            return [], GENESIS
        try:
            raw = open(self.path, "rb").read()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            raise RegisterIntegrityError([f"{REGISTER_FILE} unreadable"])
        if raw and not raw.endswith(b"\n"):
            raise RegisterIntegrityError([f"{REGISTER_FILE}: last line incomplete (torn write or truncation)"])
        lines = text.split("\n")[:-1] if text else []
        events, prev = [], GENESIS
        for i, line in enumerate(lines, 1):
            try:
                e = json.loads(line)
            except ValueError:
                raise RegisterIntegrityError([f"{REGISTER_FILE} line {i}: not valid JSON"])
            if not isinstance(e, dict) or e.get("prev_sha256") != prev or e.get("seq") != i \
                    or e.get("type") not in EVENT_TYPES:
                raise RegisterIntegrityError([f"{REGISTER_FILE} line {i}: chain, sequence or type invalid"])
            prev = digest_line(line)
            events.append(e)
        return events, prev

    @staticmethod
    def _replay(events):
        batches, trials, by_hash = {}, {}, {}
        for e in events:
            t = e["type"]
            try:
                if t == "BATCH_REGISTERED":
                    if e["batch_id"] in batches:
                        raise KeyError("batch registered twice")
                    batches[e["batch_id"]] = {"content_hash": e["content_hash"], "trial_ids": list(e["trial_ids"]),
                                              "registered_at": e["time"]}
                elif t == "TRIAL_REGISTERED":
                    tid = e["trial_id"]
                    if tid in trials or tid != f"{TRIAL_PREFIX}{len(trials) + 1:06d}":
                        raise KeyError("trial id out of sequence")
                    if e["batch_id"] not in batches or tid not in batches[e["batch_id"]]["trial_ids"]:
                        raise KeyError("trial outside its batch")
                    if spec_hash(e["spec"]) != e["spec_hash"]:
                        raise KeyError("spec hash does not match the spec")
                    first = by_hash.get(e["spec_hash"])
                    if (first is None) != (e.get("retest_of") is None) or (first and first != e["retest_of"]):
                        raise KeyError("retest link inconsistent")
                    by_hash.setdefault(e["spec_hash"], tid)
                    trials[tid] = {k: copy.deepcopy(e[k]) for k in (
                        "trial_id", "batch_id", "spec", "spec_hash", "dataset_fingerprint", "interval", "retest_of",
                        "retest_reason", "evidence", "confirmatory_eligible", "claims_eligible")}
                    trials[tid].update(registered_at=e["time"], started_at=None, result=None)
                elif t == "TRIAL_STARTED":
                    tr = trials[e["trial_id"]]
                    if tr["started_at"] is not None:
                        raise KeyError("started twice")
                    tr["started_at"] = e["time"]
                elif t == "TRIAL_RESULT":
                    tr = trials[e["trial_id"]]
                    if tr["started_at"] is None or tr["result"] is not None:
                        raise KeyError("result without start, or a second result")
                    tr["result"] = copy.deepcopy(e["result"])
            except (KeyError, TypeError) as exc:
                raise RegisterIntegrityError([f"event {e.get('seq')} ({t}) is inconsistent: {exc}"])
        return batches, trials, by_hash

    def state(self):
        events, head = self._read()
        batches, trials, by_hash = self._replay(events)
        return {"events": len(events), "chain_head": head, "batches": batches, "trials": trials, "by_hash": by_hash}

    def verify(self) -> Dict[str, Any]:
        try:
            s = self.state()
        except RegisterIntegrityError as e:
            return {"ok": False, "problems": e.problems}
        return {"ok": True, "problems": [], "events": s["events"], "trials": len(s["trials"]),
                "chain_head": s["chain_head"]}

    def trials(self) -> Dict[str, Dict[str, Any]]:
        return self.state()["trials"]

    # ----- writing
    def _append(self, now, head, start_seq, new_events) -> None:
        os.makedirs(self.dir, exist_ok=True)
        lines, seq = [], start_seq
        for ev in new_events:
            seq += 1
            line = canonical({"seq": seq, "time": iso(now), **ev, "prev_sha256": head})
            head = digest_line(line)
            lines.append(line)
        with open(self.path, "ab") as f:
            f.write(("\n".join(lines) + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())

    def _dataset_pin(self, dataset_id: str, purpose: str) -> Dict[str, Any]:
        try:
            v = self.datasets.verify(dataset_id)
        except D.DatasetNotFound as e:
            raise NotSynthetic(str(e))
        if not v["ok"]:
            raise NotSynthetic(f"dataset {dataset_id} fails its integrity check: {v['problems'][:3]}")
        decl = v["_declaration"]
        if decl.get("role") != D.SYNTHETIC or decl.get("synthetic") is not True:
            raise NotSynthetic(f"dataset {dataset_id} is not a SYNTHETIC dataset")
        if purpose not in decl.get("eligible_purposes", []):
            raise NotSynthetic(f"dataset {dataset_id} may not be used for {purpose}")
        if not v["segments"]:
            raise NotSynthetic(f"dataset {dataset_id} has no data yet")
        return {"fingerprint": v["fingerprint"], "interval": decl["interval"]}

    def register_batch(self, batch_id: str, specs: List[Dict[str, Any]], now=None) -> List[Dict[str, Any]]:
        """Register all specs atomically before anything runs. Returns the batch's trial records."""
        now = now or utcnow()
        if not isinstance(batch_id, str) or not BATCH_RE.match(batch_id):
            raise SpecInvalid("batch_id must be lower-case letters, digits, '.', '_' or '-' (max 61)")
        if not isinstance(specs, list) or not 1 <= len(specs) <= MAX_SPECS_PER_BATCH:
            raise SpecInvalid(f"a batch needs 1 to {MAX_SPECS_PER_BATCH} specs")
        norms = [normalise_spec(s) for s in specs]
        hashes = [spec_hash(n) for n in norms]
        if len(set(hashes)) != len(hashes):
            raise DuplicateSpec("the batch contains the same spec more than once; nothing was registered")
        content_hash = sha256_bytes(canonical(norms).encode())
        pins = {}
        for n in norms:
            key = (n["dataset_id"], n["purpose"])
            if key not in pins:
                pins[key] = self._dataset_pin(*key)
        os.makedirs(self.dir, exist_ok=True)
        with held_lock(self.lock_path, self.lock_timeout):
            events, head = self._read()
            batches, trials, by_hash = self._replay(events)
            if batch_id in batches:
                if batches[batch_id]["content_hash"] != content_hash:
                    raise BatchConflict(f"batch {batch_id} is already registered with different specs; "
                                        "it is never overwritten (use a new batch id)")
                return [copy.deepcopy(trials[t]) for t in batches[batch_id]["trial_ids"]]
            for n, h in zip(norms, hashes):
                if h in by_hash and "retest_reason" not in n:
                    raise DuplicateSpec(f"spec already registered as {by_hash[h]}; a retest needs an explicit "
                                        "retest_reason; nothing was registered")
                if h not in by_hash and "retest_reason" in n:
                    raise SpecInvalid("retest_reason was given for a spec that has never been registered")
            ids = [f"{TRIAL_PREFIX}{len(trials) + i + 1:06d}" for i in range(len(norms))]
            new = [{"type": "BATCH_REGISTERED", "batch_id": batch_id, "content_hash": content_hash, "trial_ids": ids}]
            for tid, n, h in zip(ids, norms, hashes):
                pin = pins[(n["dataset_id"], n["purpose"])]
                new.append({"type": "TRIAL_REGISTERED", "trial_id": tid, "batch_id": batch_id, "spec": n,
                            "spec_hash": h, "dataset_fingerprint": pin["fingerprint"], "interval": pin["interval"],
                            "retest_of": by_hash.get(h), "retest_reason": n.get("retest_reason"),
                            "evidence": D.SYNTHETIC_EVIDENCE, "confirmatory_eligible": False,
                            "claims_eligible": False})
            self._append(now, head, len(events), new)
        t = self.trials()
        return [copy.deepcopy(t[i]) for i in ids]

    def start_trial(self, trial_id: str, now=None) -> Dict[str, Any]:
        """Mark a registered trial as started. Restarting an unfinished trial returns it without a new event."""
        now = now or utcnow()
        os.makedirs(self.dir, exist_ok=True)
        with held_lock(self.lock_path, self.lock_timeout):
            events, head = self._read()
            _, trials, _ = self._replay(events)
            tr = trials.get(trial_id)
            if tr is None:
                raise TrialStateError(f"{trial_id} is not registered; trials must be registered before execution")
            if tr["result"] is not None:
                raise TrialStateError(f"{trial_id} already has a result; it cannot run again (register a retest)")
            reg = parse_iso(tr["registered_at"])
            if reg is None or now < reg:
                raise TrialStateError(f"{trial_id}: execution time {iso(now)} is before its registration")
            if tr["started_at"] is None:
                self._append(now, head, len(events), [{"type": "TRIAL_STARTED", "trial_id": trial_id}])
        return copy.deepcopy(self.trials()[trial_id])

    def record_result(self, trial_id: str, sharpe: float, n_obs: int, dataset_fingerprint: str,
                      summary: Optional[Dict[str, Any]] = None, now=None) -> Dict[str, Any]:
        now = now or utcnow()
        if isinstance(sharpe, bool) or not isinstance(sharpe, (int, float)) or not math.isfinite(sharpe):
            raise SpecInvalid("sharpe must be a finite number (per bar)")
        if isinstance(n_obs, bool) or not isinstance(n_obs, int) or n_obs < 3:
            raise SpecInvalid("n_obs must be an integer of at least 3")
        summary = summary or {}
        canonical(summary)
        with held_lock(self.lock_path, self.lock_timeout):
            events, head = self._read()
            _, trials, _ = self._replay(events)
            tr = trials.get(trial_id)
            if tr is None or tr["started_at"] is None:
                raise TrialStateError(f"{trial_id} was not started; a result needs a registered, started trial")
            if tr["result"] is not None:
                raise TrialStateError(f"{trial_id} already has a result; results are never replaced")
            if dataset_fingerprint != tr["dataset_fingerprint"]:
                raise TrialStateError(f"{trial_id}: result data {str(dataset_fingerprint)[:12]}… is not the "
                                      f"pre-registered dataset fingerprint {tr['dataset_fingerprint'][:12]}…")
            result = {"sharpe_per_bar": float(sharpe), "n_obs": n_obs, "summary": summary,
                      "evidence": D.SYNTHETIC_EVIDENCE, "confirmatory_eligible": False, "claims_eligible": False}
            self._append(now, head, len(events), [{"type": "TRIAL_RESULT", "trial_id": trial_id, "result": result}])
        return copy.deepcopy(self.trials()[trial_id])

    # ----- the declared trial population for RL2
    def population_kwargs(self, name: str) -> Dict[str, Any]:
        """Keyword arguments for ``core.stats.dsr.TrialPopulation`` covering every registered trial."""
        if not isinstance(name, str) or not name.strip():
            raise SpecInvalid("the population needs a name")
        s = self.state()
        trials = s["trials"]
        if len(trials) < 2:
            raise PopulationIncomplete("a trial population needs at least 2 registered trials")
        missing = sorted(t for t, tr in trials.items() if tr["result"] is None)
        if missing:
            raise PopulationIncomplete(f"{len(missing)} registered trial(s) have no result yet ({missing[:5]}…); "
                                       "every registered trial counts, so none can be left out")
        intervals = {tr["interval"] for tr in trials.values()}
        if len(intervals) != 1:
            raise PopulationIncomplete(f"trials use different bar intervals {sorted(intervals)}; one population "
                                       "needs one periodicity")
        step = DS.INTERVAL_MS[intervals.pop()]
        return {"name": name, "sharpe_by_trial": {t: trials[t]["result"]["sharpe_per_bar"] for t in sorted(trials)},
                "declared_n": len(trials), "periods_per_year": MS_PER_YEAR / step,
                "source": (f"research-engine synthetic candidate register {REGISTER_FILE}, {len(trials)} trials "
                           f"(retests included), chain head {s['chain_head'][:16]}; synthetic, not evidence")}
