"""RL1 synthetic data layer: determinism, roles, integrity, malformed and stale data, overwrite and substitution
refusal, RL0 integration and isolation. Temporary folders only; subprocesses load the network guard first."""
import hashlib
import json
import os
import re
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from core.research_engine import datasets as D
from core.research_engine import datasource as DS
from core.research_engine import jobs as J
from core.research_engine import orchestrator as O

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ID = "synthetic.btc.noise.s7"
NOW = datetime(2026, 11, 7, tzinfo=timezone.utc)  # long after the synthetic bars (year 2000)
H = 3_600_000

PRELUDE = textwrap.dedent(f"""
    import os, sys
    sys.path.insert(0, {APP!r})
    try:
        import of2_net_guard  # records and blocks external network, as in the parent test run
    except ImportError:
        import socket
        def _blocked(*a, **k):
            raise OSError("network blocked in dataset test subprocess")
        socket.socket.connect = _blocked
        socket.getaddrinfo = _blocked
""")


def src(**kw):
    args = dict(symbol="SYNBTC", interval="1h", seed=7)
    args.update(kw)
    return DS.SyntheticSource(**args)


@pytest.fixture
def store(tmp_path):
    return D.DatasetStore(str(tmp_path / "re"))


@pytest.fixture
def filled(store):
    s = src()
    store.declare(ID, s, now=NOW)
    store.append_segment(ID, s, 0, 100, now=NOW)
    store.append_segment(ID, s, 100, 50, now=NOW)
    return store, s


def _tree(path):
    out = {}
    for d, _, files in os.walk(str(path)):
        for fn in files:
            if fn.endswith(".lock"):
                continue
            with open(os.path.join(d, fn), "rb") as f:
                out[os.path.relpath(os.path.join(d, fn), str(path))] = hashlib.sha256(f.read()).hexdigest()
    return out


def _ds_dir(store, did=ID):
    return os.path.join(store.dir, did)


def _events(store, kind=None):
    return [e for e in store.journal() if kind is None or e["event"] == kind]


# ============================================================================ determinism
@pytest.mark.parametrize("world", ["noise", "planted"])
@pytest.mark.parametrize("splits", [[300], [1, 299], [70, 1, 229], [100, 100, 100], [299, 1]])
def test_bars_do_not_depend_on_how_the_range_is_split(world, splits):
    whole = src(world=world).bars(0, 300)
    parts, i = [], 0
    for n in splits:
        parts += src(world=world).bars(i, n)
        i += n
    assert parts == whole


# Pinned with numpy 2.0.2. NumPy keeps PCG64 / SeedSequence streams stable across releases; a change here means
# the fixtures changed and every dependent fingerprint must be treated as new.
GOLDEN = {"noise": "25c9534fca1617a955eb04a4ec2132ec845b207b927dda3a180f1ef635f8b1b6",
          "planted": "70ca748d534bba749fab8c4c0fc93c633bedd10c5aab741829294f912457f66e"}


@pytest.mark.parametrize("world", ["noise", "planted"])
def test_fixture_bytes_match_the_pinned_golden_hash(world):
    data = D.rows_to_csv(DS.SyntheticSource("SYNGOLD", "1h", seed=42, world=world).bars(0, 500))
    assert hashlib.sha256(data).hexdigest() == GOLDEN[world]


@pytest.mark.parametrize("change", [dict(seed=8), dict(world="planted"), dict(symbol="SYNETH"), dict(interval="4h"),
                                    dict(start_price=101.0), dict(sigma=0.02), dict(spread=0.005),
                                    dict(start_ms=DS.SYNTHETIC_EPOCH_MS + H)])
def test_any_parameter_change_changes_the_fingerprint_and_the_bars(change):
    a, b = src(), src(**change)
    assert a.fingerprint != b.fingerprint
    assert D.rows_to_csv(a.bars(0, 50)) != D.rows_to_csv(b.bars(0, 50))
    assert src().fingerprint == a.fingerprint


def test_independent_ingests_with_the_same_inputs_give_the_same_fingerprint(tmp_path):
    fps = []
    for name in ("a", "b"):
        st = D.DatasetStore(str(tmp_path / name))
        st.declare(ID, src(), now=NOW)
        st.append_segment(ID, src(), 0, 120, now=NOW)
        fps.append(st.fingerprint(ID))
    assert fps[0] == fps[1] and len(fps[0]) == 64


def test_planted_world_contains_its_documented_signal_and_noise_does_not():
    def agreement(world):
        c = np.array([r["close"] for r in src(world=world, seed=3, beta=0.004).bars(0, 4000)])
        r = np.diff(np.log(c))
        return float(np.mean(np.sign(r[1:]) == np.sign(r[:-1])))
    assert agreement("planted") > 0.58 and abs(agreement("noise") - 0.5) < 0.03


def test_synthetic_bars_cannot_pass_as_real_market_data():
    rows = src().bars(0, 24 * 366)
    assert datetime.fromtimestamp(rows[-1]["created_at"] / 1000, timezone.utc).year <= 2001
    for real in ("BTCUSDT", "ETHUSDT", "synbtc", "SYN", "XSYNBTC"):
        with pytest.raises(DS.SourceError):
            src(symbol=real)


@pytest.mark.parametrize("bad", [dict(interval="2h"), dict(world="trend"), dict(seed=-1), dict(seed=True),
                                 dict(seed=1.5), dict(start_ms=DS.SYNTHETIC_EPOCH_MS + 1), dict(sigma=0),
                                 dict(start_price=-1), dict(beta=float("nan")), dict(spread="x")])
def test_invalid_source_parameters_are_refused(bad):
    with pytest.raises(DS.SourceError):
        src(**bad)


# ============================================================================ roles and purposes
@pytest.mark.parametrize("role,needs", [(D.EXPLORATION, "D-14"), (D.CONSUMED, "never loadable"),
                                        (D.CONFIRMATORY, "D-24"), ("HOLDOUT", "unknown role")])
def test_real_data_roles_are_not_enabled_in_rl1(store, role, needs):
    with pytest.raises(D.RoleRefused) as e:
        store.declare(ID, src(), role=role, now=NOW)
    assert needs in str(e.value)
    assert not os.path.exists(_ds_dir(store))
    assert _events(store, "REFUSED")[-1]["action"] == "declare"


def test_only_the_synthetic_source_can_be_declared(store):
    class Public:
        kind = "public"
        fingerprint = "f" * 64
        interval = "1h"
    with pytest.raises(D.RoleRefused) as e:
        store.declare(ID, Public(), now=NOW)
    assert "no public adapter" in str(e.value)


def test_role_constants_match_the_register_and_d24_is_not_enabled():
    text = open(os.path.join(APP, "research", "hypotheses.py"), encoding="utf-8").read()
    assert re.search(r'FORBIDDEN_DATA_FROM = "([0-9-]+)"', text).group(1) == D.CONSUMED_FROM
    assert D.CONFIRMATORY_START is None and D.ENABLED_ROLES == (D.SYNTHETIC,)
    assert D.ROLE_PURPOSES[D.CONSUMED] == () and D.ROLE_PURPOSES[D.CONFIRMATORY] == ()
    assert all(D.PROFITABILITY_CLAIM not in p for p in D.ROLE_PURPOSES.values())


@pytest.mark.parametrize("purpose", [D.PIPELINE_TEST, D.DEVELOPMENT])
def test_synthetic_data_loads_for_pipeline_and_development_and_is_labelled_ineligible(filled, purpose):
    store, _ = filled
    ld = store.load(ID, purpose)
    assert ld.synthetic and ld.role == D.SYNTHETIC and ld.purpose == purpose
    assert ld.confirmatory_eligible is False and ld.claims_eligible is False
    assert ld.evidence == D.SYNTHETIC_EVIDENCE and "INELIGIBLE" in ld.evidence
    attrs = ld.frame.attrs["dataset"]
    assert attrs["confirmatory_eligible"] is False and attrs["claims_eligible"] is False and attrs["synthetic"]
    assert list(ld.frame.columns) == ["timestamp", "created_at", "Open", "High", "Low", "Close", "Volume"]
    assert len(ld.frame) == 150 and ld.frame["created_at"].is_monotonic_increasing


@pytest.mark.parametrize("purpose", [D.CONFIRMATORY_EVIDENCE, D.PROFITABILITY_CLAIM])
def test_synthetic_data_is_refused_as_evidence_or_for_claims(filled, purpose):
    store, _ = filled
    with pytest.raises(D.PurposeRefused) as e:
        store.load(ID, purpose)
    assert "INELIGIBLE" in str(e.value) and purpose in str(e.value)


def test_unknown_purpose_is_refused(filled):
    with pytest.raises(D.PurposeRefused):
        filled[0].load(ID, "backtest_report")


def test_the_declaration_records_ineligibility(filled):
    decl = json.load(open(os.path.join(_ds_dir(filled[0]), "dataset.json"), encoding="utf-8"))
    assert decl["synthetic"] is True and decl["role"] == "SYNTHETIC"
    assert decl["confirmatory_eligible"] is False and decl["claims_eligible"] is False
    assert decl["eligible_purposes"] == ["pipeline_test", "development"]


# ============================================================================ integrity
def _seg(store, seq, ext):
    return os.path.join(_ds_dir(store), f"seg-{seq:06d}.{ext}")


def _edit_csv(store):
    """Change one digit in the middle of segment 1."""
    p = _seg(store, 1, "csv")
    data = bytearray(open(p, "rb").read())
    i = next(k for k in range(len(data) // 2, len(data)) if chr(data[k]).isdigit())
    data[i] = ord("5") if data[i] != ord("5") else ord("6")
    open(p, "wb").write(bytes(data))


def _delete_csv(store):
    os.remove(_seg(store, 1, "csv"))


def _delete_first_manifest(store):
    os.remove(_seg(store, 1, "manifest.json"))


def _edit_manifest_rows(store):
    p = _seg(store, 2, "manifest.json")
    m = json.load(open(p))
    m["rows"] = 49
    open(p, "w").write(json.dumps(m))


def _edit_declaration_role(store):
    p = os.path.join(_ds_dir(store), "dataset.json")
    d = json.load(open(p))
    d["role"], d["confirmatory_eligible"] = "CONFIRMATORY", True
    open(p, "w").write(json.dumps(d))


def _extra_file(store):
    open(os.path.join(_ds_dir(store), "seg-000002-copy.csv"), "w").write("x")


def _swap_segments(store):
    a, b = _seg(store, 1, "csv"), _seg(store, 2, "csv")
    da, db = open(a, "rb").read(), open(b, "rb").read()
    open(a, "wb").write(db)
    open(b, "wb").write(da)


def _rewrite_csv_and_its_hash(store):
    """Replace segment 1 with different valid bars and fix its manifest hash: the chain breaks at segment 2."""
    p = _seg(store, 1, "csv")
    new = D.rows_to_csv(src(seed=99).bars(0, 100))
    open(p, "wb").write(new)
    mp = _seg(store, 1, "manifest.json")
    m = json.load(open(mp))
    m["csv_sha256"] = hashlib.sha256(new).hexdigest()
    open(mp, "w").write(json.dumps(m))


def _orphan_with_gap(store):
    open(_seg(store, 5, "csv"), "wb").write(b"x")


TAMPERS = [_edit_csv, _delete_csv, _delete_first_manifest, _edit_manifest_rows, _edit_declaration_role,
           _extra_file, _swap_segments, _rewrite_csv_and_its_hash, _orphan_with_gap]


@pytest.mark.parametrize("tamper", TAMPERS, ids=[t.__name__[1:] for t in TAMPERS])
def test_any_change_to_stored_data_is_detected_and_nothing_is_served(filled, tamper):
    store, s = filled
    for f in os.listdir(_ds_dir(store)):
        os.chmod(os.path.join(_ds_dir(store), f), 0o666)
    tamper(store)
    v = store.verify(ID)
    assert not v["ok"] and v["problems"] and v["fingerprint"] is None
    with pytest.raises(D.DatasetIntegrityError):
        store.load(ID, D.DEVELOPMENT)
    with pytest.raises(D.DatasetError):
        store.append_segment(ID, s, 150, 10, now=NOW)
    assert store.status()["datasets"][ID]["state"] == "INTEGRITY_FAILURE"


def test_removing_the_last_segment_changes_the_fingerprint(filled):
    store, _ = filled
    fp = store.fingerprint(ID)
    os.remove(_seg(store, 2, "manifest.json"))
    os.remove(_seg(store, 2, "csv"))
    assert store.verify(ID)["ok"]  # a shorter chain is still internally consistent ...
    with pytest.raises(D.FingerprintMismatch):  # ... so callers pin the fingerprint they expect
        store.load(ID, D.DEVELOPMENT, expect_fingerprint=fp)


def test_verify_and_status_are_read_only(filled):
    store, _ = filled
    before = _tree(store.engine_root)
    store.verify(ID)
    store.status()
    store.load(ID, D.DEVELOPMENT)
    assert _tree(store.engine_root) == before


def test_the_ingest_journal_is_hash_chained(filled):
    store, _ = filled
    assert [e["event"] for e in store.journal()] == ["DECLARED", "APPENDED", "APPENDED"]
    lines = open(store.journal_path, "rb").read().splitlines(keepends=True)
    lines[1] = lines[1].replace(b'"rows":100', b'"rows":101')
    open(store.journal_path, "wb").write(b"".join(lines))
    with pytest.raises(D.DatasetIntegrityError):
        store.journal()


# ============================================================================ no silent substitution
def test_a_missing_dataset_is_not_replaced_by_another(filled):
    store, _ = filled
    with pytest.raises(D.DatasetNotFound) as e:
        store.load("synthetic.btc.noise.s8", D.DEVELOPMENT)
    assert "no other dataset is substituted" in str(e.value)


def test_a_different_fingerprint_is_refused(filled):
    with pytest.raises(D.FingerprintMismatch):
        filled[0].load(ID, D.DEVELOPMENT, expect_fingerprint="0" * 64)
    assert filled[0].load(ID, D.DEVELOPMENT, expect_fingerprint=filled[0].fingerprint(ID)).segments == 2


@pytest.mark.parametrize("other", [dict(seed=8), dict(world="planted"), dict(symbol="SYNETH")])
def test_data_from_another_source_is_refused(filled, other):
    store, _ = filled
    before = _tree(store.dir)
    with pytest.raises(D.SourceMismatch):
        store.append_segment(ID, src(**other), 150, 10, now=NOW)
    after = _tree(store.dir)
    assert {k: v for k, v in after.items() if k != D.JOURNAL_FILE} == \
        {k: v for k, v in before.items() if k != D.JOURNAL_FILE}
    assert _events(store, "REFUSED")[-1]["error"] == "SourceMismatch"


@pytest.mark.parametrize("bad_id", ["btc", "real.btc", "synthetic.", "synthetic.BTC", "synthetic.a/b",
                                    "synthetic.a\\b", "synthetic.a b", "../synthetic.x", 7])
def test_dataset_ids_are_validated(store, bad_id):
    with pytest.raises(D.DatasetError):
        store.declare(bad_id, src(), now=NOW)


# ============================================================================ overwrite refusal
def test_redeclaring_identically_is_a_no_op(filled):
    store, s = filled
    before = _tree(store.dir)
    store.declare(ID, s, now=NOW + timedelta(days=1))
    assert _tree(store.dir) == before


@pytest.mark.parametrize("change", [dict(seed=8), dict(world="planted"), dict(interval="4h")])
def test_redeclaring_differently_is_refused(filled, change):
    store, _ = filled
    before = {k: v for k, v in _tree(store.dir).items() if k != D.JOURNAL_FILE}
    with pytest.raises(D.DatasetConflict):
        store.declare(ID, src(**change), now=NOW)
    assert {k: v for k, v in _tree(store.dir).items() if k != D.JOURNAL_FILE} == before


def test_repeating_an_append_returns_the_existing_segment_and_writes_nothing(filled):
    store, s = filled
    before = _tree(store.dir)
    man = store.append_segment(ID, s, 0, 100, now=NOW + timedelta(days=3))
    assert man["seq"] == 1 and man["ingested_at"].startswith("2026-11-07")
    assert _tree(store.dir) == before


@pytest.mark.parametrize("start,count", [(0, 50), (50, 100), (99, 10), (120, 60), (0, 150)])
def test_overlapping_appends_are_refused(filled, start, count):
    store, s = filled
    with pytest.raises(D.SegmentOverlap):
        store.append_segment(ID, s, start, count, now=NOW)
    assert store.verify(ID)["segments"] == 2


def test_non_contiguous_synthetic_appends_are_refused(filled):
    store, s = filled
    with pytest.raises(D.DatasetError) as e:
        store.append_segment(ID, s, 151, 10, now=NOW)
    assert "contiguous" in str(e.value)


def test_stored_files_are_write_once(filled):
    store, _ = filled
    with pytest.raises(J.OutputExists):
        J.write_once_bytes(_seg(store, 1, "csv"), b"replacement")
    for name in dir(store):
        assert not re.search(r"delete|remove|overwrite|replace|rewrite|purge", name, re.I), name


def test_an_interrupted_ingest_is_completed_on_retry(store, monkeypatch):
    s = src()
    store.declare(ID, s, now=NOW)
    real = D.write_once_bytes

    def crash_on_manifest(path, data):
        if path.endswith(".manifest.json"):
            raise KeyboardInterrupt("simulated crash between data and manifest")
        return real(path, data)

    monkeypatch.setattr(D, "write_once_bytes", crash_on_manifest)
    with pytest.raises(KeyboardInterrupt):
        store.append_segment(ID, s, 0, 100, now=NOW)
    monkeypatch.setattr(D, "write_once_bytes", real)
    v = store.verify(ID)
    assert v["ok"] and v["segments"] == 0 and any("interrupted ingest" in n for n in v["notes"])
    man = store.append_segment(ID, s, 0, 100, now=NOW)
    assert man["seq"] == 1 and store.verify(ID)["notes"] == []


def test_an_interrupted_ingest_with_different_bars_is_not_overwritten(store):
    s = src()
    store.declare(ID, s, now=NOW)
    os.makedirs(_ds_dir(store), exist_ok=True)
    open(_seg(store, 1, "csv"), "wb").write(D.rows_to_csv(src(seed=1).bars(0, 100)))
    with pytest.raises(D.DatasetConflict):
        store.append_segment(ID, s, 0, 100, now=NOW)


def test_concurrent_identical_appends_create_one_segment(tmp_path):
    root = str(tmp_path / "re")
    D.DatasetStore(root).declare(ID, src(), now=NOW)
    code = PRELUDE + textwrap.dedent(f"""
        import json
        from datetime import datetime, timezone
        from core.research_engine import datasets as D, datasource as DS
        st = D.DatasetStore({root!r})
        m = st.append_segment({ID!r}, DS.SyntheticSource("SYNBTC", "1h", seed=7), 0, 200,
                              now=datetime(2026, 11, 7, tzinfo=timezone.utc))
        print(json.dumps({{"seq": m["seq"], "sha": m["csv_sha256"]}}))
    """)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    procs = [subprocess.Popen([sys.executable, "-c", code], cwd=APP, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, env=env) for _ in range(4)]
    outs = []
    for p in procs:
        out, err = p.communicate(timeout=180)
        assert p.returncode == 0, err
        outs.append(json.loads(out))
    assert {o["seq"] for o in outs} == {1} and len({o["sha"] for o in outs}) == 1
    st = D.DatasetStore(root)
    assert st.verify(ID)["segments"] == 1 and len(_events(st, "APPENDED")) == 1


# ============================================================================ malformed and incomplete data
GOOD = {"created_at": 0, "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 5.0}


def _rows(*changes):
    rows = [dict(GOOD, created_at=i * H) for i in range(3)]
    for i, ch in changes:
        if ch == "DROP_CLOSE":
            rows[i].pop("close")
        else:
            rows[i].update(ch)
    return rows


MALFORMED = {
    "empty": [],
    "not_a_list": {"created_at": 0},
    "missing_column": _rows((1, "DROP_CLOSE")),
    "extra_column": _rows((1, {"vwap": 1.0})),
    "bool_time": _rows((0, {"created_at": False})),
    "float_time": _rows((0, {"created_at": 0.0})),
    "off_grid": _rows((1, {"created_at": H + 1})),
    "duplicate": _rows((1, {"created_at": 0})),
    "out_of_order": _rows((2, {"created_at": 0})),
    "nan_price": _rows((1, {"close": float("nan")})),
    "inf_price": _rows((1, {"high": float("inf")})),
    "zero_price": _rows((1, {"low": 0.0})),
    "negative_volume": _rows((1, {"volume": -1.0})),
    "string_price": _rows((1, {"open": "10"})),
    "high_below_close": _rows((1, {"high": 10.4})),
    "low_above_open": _rows((1, {"low": 10.1})),
}


@pytest.mark.parametrize("name", list(MALFORMED))
def test_malformed_bars_are_refused(name):
    with pytest.raises(D.MalformedData):
        D.validate_rows(MALFORMED[name], H, None)


def test_gaps_are_counted_never_filled():
    rows = [dict(GOOD, created_at=t * H) for t in (10, 11, 14, 15)]
    q = D.validate_rows(rows, H, None, prev_last_ms=7 * H)
    assert (q["rows"], q["missing_bars_inside"], q["missing_bars_before"]) == (4, 2, 2)


def test_incomplete_bars_are_refused_at_ingest_and_leave_the_dataset_degraded(store):
    s = src()
    store.declare(ID, s, now=NOW)
    too_early = datetime.fromtimestamp((s.open_ms(99) + H - 1) / 1000, timezone.utc)  # bar 99 not complete yet
    with pytest.raises(D.IncompleteBar):
        store.append_segment(ID, s, 0, 100, now=too_early)
    assert not os.path.exists(_seg(store, 1, "csv"))
    st = store.status()["datasets"][ID]
    assert st["state"] == "DEGRADED" and "not complete" in st["last_failure"]
    ok_time = datetime.fromtimestamp((s.open_ms(99) + H) / 1000, timezone.utc)
    store.append_segment(ID, s, 0, 100, now=ok_time)
    assert store.status()["datasets"][ID]["state"] == "OK"


def test_a_faulty_generator_is_refused_and_nothing_is_written(store):
    class Faulty(DS.SyntheticSource):
        def bars(self, start_index, count):
            rows = super().bars(start_index, count)
            rows[5]["high"] = rows[5]["low"] / 2
            return rows

    store.declare(ID, src(), now=NOW)
    with pytest.raises(D.MalformedData):
        store.append_segment(ID, Faulty("SYNBTC", "1h", seed=7), 0, 50, now=NOW)
    assert sorted(os.listdir(_ds_dir(store))) == ["dataset.json"]
    assert store.status()["datasets"][ID]["state"] == "DEGRADED"


@pytest.mark.parametrize("data", [b"", b"time,open\n1,2\n", D.CSV_HEADER.encode() + b"\n1,2,3\n",
                                  D.CSV_HEADER.encode() + b"\n1,a,3,4,5,6\n", D.CSV_HEADER.encode() + b"\n1,2,3,4,5,6",
                                  ("é" + D.CSV_HEADER).encode("utf-8")])
def test_malformed_segment_files_are_refused(data):
    with pytest.raises(D.MalformedData):
        D.csv_to_rows(data)


def test_csv_round_trip_is_exact():
    rows = src().bars(0, 200)
    assert D.csv_to_rows(D.rows_to_csv(rows)) == rows


# ============================================================================ freshness
def _at_bar(s, index, extra_ms=0):
    """The moment bar ``index`` has just completed."""
    return datetime.fromtimestamp((s.open_ms(index) + H + extra_ms) / 1000, timezone.utc)


def test_fresh_data_loads_with_its_lag(filled):
    store, s = filled
    ld = store.load(ID, D.DEVELOPMENT, now=_at_bar(s, 149, 10), max_lag_bars=0)
    assert ld.lag_bars == 0
    ld = store.load(ID, D.DEVELOPMENT, now=_at_bar(s, 152), max_lag_bars=3)
    assert ld.lag_bars == 3


def test_stale_data_is_refused(filled):
    store, s = filled
    with pytest.raises(D.DatasetStale) as e:
        store.load(ID, D.DEVELOPMENT, now=_at_bar(s, 153), max_lag_bars=3)
    assert "4 bars behind" in str(e.value)
    with pytest.raises(D.DatasetStale):
        store.load(ID, D.DEVELOPMENT, now=NOW, max_lag_bars=24)


def test_data_newer_than_now_is_an_integrity_failure(filled):
    store, s = filled
    with pytest.raises(D.DatasetIntegrityError):
        store.load(ID, D.DEVELOPMENT, now=_at_bar(s, 148), max_lag_bars=5)


@pytest.mark.parametrize("kw", [dict(max_lag_bars=1), dict(now=NOW, max_lag_bars=-1),
                                dict(now=NOW, max_lag_bars=True), dict(now=NOW, max_lag_bars=1.5)])
def test_freshness_arguments_are_validated(filled, kw):
    with pytest.raises(D.DatasetError):
        filled[0].load(ID, D.DEVELOPMENT, **kw)


def test_without_a_freshness_check_historical_synthetic_data_loads(filled):
    assert filled[0].load(ID, D.DEVELOPMENT).lag_bars is None


# ============================================================================ RL0 integration (RL0 files unchanged)
def _ingest_plan():
    return [{"kind": "INGEST_SYNTHETIC", "params": {"dataset_id": ID, "start_index": i * 100, "count": 100},
             "key": f"{ID}:{i}"} for i in range(3)]


def test_ingest_runs_as_rl0_jobs_and_reruns_create_nothing(tmp_path):
    root = str(tmp_path / "re")
    st = D.DatasetStore(root)
    st.declare(ID, src(), now=NOW)
    handlers = {"INGEST_SYNTHETIC": D.ingest_handler(st, {ID: src()})}
    res = O.Orchestrator(root, handlers=handlers, now_fn=lambda: NOW).run_cycle(_ingest_plan())
    assert res["status"] == "COMPLETED" and res["cycle"]["succeeded"] == 3
    assert st.verify(ID)["segments"] == 3 and st.verify(ID)["rows"] == 300
    again = O.Orchestrator(root, handlers=handlers, now_fn=lambda: NOW).run_cycle(_ingest_plan())
    assert again["cycle"]["claimed"] == 0 and len(_events(st, "APPENDED")) == 3
    assert J.JobStore(root).verify()["ok"]


def test_a_crash_after_appending_is_retried_without_a_duplicate_segment(tmp_path):
    root = str(tmp_path / "re")
    D.DatasetStore(root).declare(ID, src(), now=NOW)
    code = PRELUDE + textwrap.dedent(f"""
        from datetime import datetime, timezone
        from core.research_engine import datasets as D, datasource as DS, orchestrator as O
        st = D.DatasetStore({root!r})
        inner = D.ingest_handler(st, {{{ID!r}: DS.SyntheticSource("SYNBTC", "1h", seed=7)}})
        def crash_after(ctx):
            inner(ctx)
            os._exit(7)  # segment written, job result never recorded
        plan = [{{"kind": "INGEST_SYNTHETIC", "params": {{"dataset_id": {ID!r}, "start_index": 0, "count": 100}},
                  "key": "{ID}:0"}}]
        O.Orchestrator({root!r}, handlers={{"INGEST_SYNTHETIC": crash_after}}).run_cycle(plan)
    """)
    p = subprocess.run([sys.executable, "-c", code], cwd=APP, capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert p.returncode == 7, p.stderr
    st = D.DatasetStore(root)
    assert st.verify(ID)["segments"] == 1
    handlers = {"INGEST_SYNTHETIC": D.ingest_handler(st, {ID: src()})}
    res = O.Orchestrator(root, handlers=handlers).run_cycle(_ingest_plan()[:1])
    assert len(res["cycle"]["recovered"]) == 1 and res["cycle"]["succeeded"] == 1
    assert st.verify(ID)["segments"] == 1 and len(_events(st, "APPENDED")) == 1


# ============================================================================ isolation
FORBIDDEN = ("core.history", "core.data_quality", "core.coinex_client", "core.core_data", "core.live_data",
             "core.paper_trader", "core.trade_execution", "core.safety_halt", "core.safety_limits", "core.venues",
             "core.forward", "core.session", "requests", "urllib3", "http.client", "urllib.request", "ccxt",
             "websockets", "main", "run_paper")


def test_the_data_layer_imports_no_network_exchange_or_trading_module():
    p = subprocess.run([sys.executable, "-c", PRELUDE + textwrap.dedent("""
        import json
        before = set(sys.modules)
        from core.research_engine import datasets, datasource
        print(json.dumps(sorted(set(sys.modules) - before)))
    """)], cwd=APP, capture_output=True, text=True, timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert p.returncode == 0, p.stderr
    loaded = set(json.loads(p.stdout))
    assert sorted(m for m in loaded if m in FORBIDDEN or m.startswith(("core.capital", "core.safety"))) == []


def test_the_engine_writes_only_inside_its_root(tmp_path):
    root = tmp_path / "work" / "re"
    os.makedirs(root.parent)
    (root.parent / "other.txt").write_text("x")
    before = _tree(tmp_path)
    st = D.DatasetStore(str(root))
    st.declare(ID, src(), now=NOW)
    st.append_segment(ID, src(), 0, 30, now=NOW)
    st.load(ID, D.PIPELINE_TEST)
    after = _tree(tmp_path)
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    assert changed and all(k.startswith(os.path.join("work", "re", "datasets") + os.sep) for k in changed)


def test_default_location_is_under_the_research_engine_state(monkeypatch, tmp_path):
    monkeypatch.setenv("OF2_STATE_DIR", str(tmp_path / "st"))
    assert D.DatasetStore().dir == os.path.join(str(tmp_path / "st"), "research_engine", "datasets")
    assert not (tmp_path / "st").exists()


def test_live_trading_is_still_locked():
    from core.trade_execution import LIVE_TRADING_LOCKED
    assert LIVE_TRADING_LOCKED is True
