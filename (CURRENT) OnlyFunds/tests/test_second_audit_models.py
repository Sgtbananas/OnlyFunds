"""Second audit: ledger reset, model integrity and refusal behaviour. Offline; temporary files only."""
import importlib.util
import json
import os

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

from core import ml_filter, model_integrity
from core.paper_trader import PaperSettings, PaperTrader
from core import paper_trader as PT
from tests.synthetic import synthetic_ohlcv

_spec = importlib.util.spec_from_file_location(
    "atr_tuner_under_test", os.path.join(os.path.dirname(os.path.dirname(__file__)), "legacy", "atr_tuner.py"))
atr_tuner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(atr_tuner)


class Evil:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _trained(tmp_path):
    frames = {f"P{i}": synthetic_ohlcv(3000, seed=100 + i, cycle=0) for i in range(3)}
    path = str(tmp_path / "m.pkl")
    ml_filter.train_filter(frames, save_path=path)
    return path


def test_real_model_passes_and_a_changed_model_is_refused(tmp_path):
    path = _trained(tmp_path)
    model_integrity.record(path)
    assert model_integrity.verified(path) and ml_filter.load_bundle(path) is not None
    with open(path, "ab") as f:
        f.write(b"x")
    assert not model_integrity.verified(path)


@pytest.mark.parametrize("wrap", [lambda e: {"model": e}, lambda e: np.array([e], dtype=object)],
                         ids=["plain_object", "inside_object_array"])
def test_replaced_model_and_fingerprint_cannot_run_code(tmp_path, wrap):
    marker = tmp_path / "executed.txt"
    path = str(tmp_path / "ml_filter.pkl")
    joblib.dump(wrap(Evil(str(marker))), path)
    if marker.exists():
        marker.unlink()                                  # dumping an object array never calls it, but stay exact
    model_integrity.record(path)                         # the attacker replaced the fingerprint too
    assert not model_integrity.verified(path)
    assert not marker.exists()


def test_load_model_reports_a_refusal_instead_of_no_model(tmp_path):
    import ast
    source = open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "main.py"), encoding="utf-8").read()
    fn = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "load_model")
    body = [n for n in fn.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    assert [ast.dump(n) for n in body] == [ast.dump(ast.parse("def f(path): return load_bundle(path)").body[0].body[0])]
    path = str(tmp_path / "ml_filter.pkl")
    joblib.dump({"model": None}, path)
    assert not model_integrity.verified(path)
    with pytest.raises(model_integrity.ModelRefused, match="fingerprint"):      # main's loader raises: a refusal is never "no model"
        ml_filter.load_bundle(path)


def test_continuous_learning_records_the_model_it_saves():
    source = open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts", "continuous_learning.py"),
                  encoding="utf-8").read()
    assert source.index("save_path=MODEL_PATH") < source.index("model_integrity.record(MODEL_PATH)")


def test_atr_tuner_loads_only_a_recorded_real_model(tmp_path):
    path = str(tmp_path / "atr.pkl")
    x, y = np.random.default_rng(1).normal(size=(40, 3)), np.random.default_rng(2).normal(size=40)
    joblib.dump(RandomForestRegressor(n_estimators=3, random_state=1).fit(x, y), path)
    with pytest.raises(model_integrity.ModelRefused, match="load_atr_tuner.*fingerprint"):      # not recorded: refused, never "no model"
        atr_tuner.load_atr_tuner(path)
    model_integrity.record(path)
    assert atr_tuner.load_atr_tuner(path) is not None
    with open(path, "ab") as f:
        f.write(b"x")
    with pytest.raises(model_integrity.ModelRefused, match="load_atr_tuner.*fingerprint mismatch"):
        atr_tuner.load_atr_tuner(path)
    assert atr_tuner.load_atr_tuner(str(tmp_path / "none.pkl")) is None         # no file at all is still "no model"


def test_reset_keeps_old_archive_but_does_not_inherit_its_drawdown(tmp_path):
    trader = PaperTrader(PaperSettings(), str(tmp_path))
    archive = tmp_path / "archive"
    assert os.path.dirname(trader.ledger_path) == str(tmp_path)
    archive.mkdir()
    rows = [{"equity": 100.0}, {"equity": 60.0}]
    (archive / "equity_history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    trader.reset()
    assert not archive.exists() and len(list(tmp_path.glob("archive_reset_*"))) == 1
    trader.ledger["equity_history"] = [{"time": str(i), "equity": 100.0} for i in range(PT.MAX_EQUITY_POINTS + 10)]
    trader.save()
    assert trader.ledger["archived_equity"]["max_drawdown_pct"] == 0.0
